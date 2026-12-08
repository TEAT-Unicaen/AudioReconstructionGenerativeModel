"""Download the clean recordings listed in clean_music_metadata.csv."""

import argparse
import csv
import math
import os
import random
import re
import sys
import tempfile
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

import internetarchive
import miniaudio
import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = SCRIPT_DIR / "clean_music_metadata.csv"
DEFAULT_OUTPUT = SCRIPT_DIR.parent / "denoiser" / "dataset" / "music"
SPLIT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}
SAMPLE_RATE = 44100
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".oga", ".aiff", ".aif", ".mp3"}
REQUEST_DELAY_SECONDS = 0.15


def _search_items(recording, archive_session):
    composer = recording["composer"].replace("\\", "\\\\").replace('"', '\\"')
    movement = re.sub(r"\s*\([^)]*\)", "", recording["movement"]).strip()
    movement = re.sub(r"^\s*\d+\s*[.)-]?\s*", "", movement).strip() or movement
    movement = movement.replace("\\", "\\\\").replace('"', '\\"')
    composition = recording["composition"].replace("\\", "\\\\").replace('"', '\\"')
    queries = [
        f'creator:"{composer}" AND title:"{movement}"',
        f'title:"{movement}" AND title:"{composition}"',
        f'title:"{movement}"',
    ]
    for query in queries:
        items = list(
            archive_session.search_items(
                query,
                fields=["identifier", "title"],
                params={"rows": 30},
                max_retries=3,
            )
        )
        time.sleep(REQUEST_DELAY_SECONDS)
        if items:
            return items
    return []


def _normalized_text(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _text_similarity(left, right):
    left_words = set(_normalized_text(left).split())
    right_words = set(_normalized_text(right).split())
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words | right_words)


def _audio_files(item_identifier, metadata_cache, archive_session):
    if item_identifier not in metadata_cache:
        metadata_cache[item_identifier] = internetarchive.get_item(
            item_identifier,
            archive_session=archive_session,
            request_kwargs={"timeout": 30},
        )
        time.sleep(REQUEST_DELAY_SECONDS)
    item = metadata_cache[item_identifier]
    metadata = item.metadata
    for archive_file in item.get_files():
        file_metadata = archive_file.metadata
        name = file_metadata.get("name", "")
        if Path(name).suffix.lower() not in AUDIO_SUFFIXES:
            continue
        try:
            duration = float(file_metadata.get("length", 0))
        except (TypeError, ValueError):
            duration = 0.0
        yield (
            name,
            duration,
            metadata.get("title", ""),
            archive_file,
        )


def _find_recording(recording, items, metadata_cache, archive_session):
    expected_duration = float(recording["seconds"])
    candidates = []
    items = sorted(
        items,
        key=lambda item: max(
            _text_similarity(recording["movement"], item.get("title", "")),
            _text_similarity(recording["composition"], item.get("title", "")) * 0.5,
        ),
        reverse=True,
    )[:10]
    for item in items:
        try:
            for name, duration, item_title, archive_file in _audio_files(
                item["identifier"], metadata_cache, archive_session
            ):
                title_score = max(
                    _text_similarity(recording["movement"], name),
                    _text_similarity(recording["movement"], item_title),
                )
                if duration:
                    duration_error = abs(duration - expected_duration)
                    if duration_error > max(30.0, expected_duration * 0.2):
                        continue
                    duration_score = 1.0 - duration_error / max(expected_duration, 1)
                else:
                    duration_score = 0.0
                candidates.append(
                    (
                        title_score * 2 + duration_score,
                        item["identifier"],
                        name,
                        archive_file,
                    )
                )
                time.sleep(REQUEST_DELAY_SECONDS)
        except (requests.RequestException, OSError, RuntimeError) as error:
            print(
                f"  Metadata indisponible pour {item.get('identifier', '?')}: {error}",
                file=sys.stderr,
            )

    if not candidates:
        return None
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    score, identifier, name, archive_file = candidates[0]
    if score < 0.5:
        return None
    return identifier, name, archive_file


def _download_audio(archive_file, destination):
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing audio file: {destination}"
        )

    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary_dir:
        filename = Path(archive_file.metadata["name"]).name
        downloaded_path = Path(temporary_dir) / filename
        if not archive_file.download(
            file_path=filename,
            destdir=temporary_dir,
            retries=3,
            timeout=60,
        ):
            raise OSError(
                f"Internet Archive could not download "
                f"{archive_file.metadata['name']}"
            )
        if downloaded_path.suffix.lower() == ".mp3":
            decoded = miniaudio.decode_file(
                str(downloaded_path),
                output_format=miniaudio.SampleFormat.FLOAT32,
            )
            audio = np.asarray(decoded.samples, dtype=np.float32).reshape(
                -1, decoded.nchannels
            )
            sample_rate = decoded.sample_rate
        else:
            audio, sample_rate = sf.read(
                downloaded_path, dtype="float32", always_2d=True
            )
        if sample_rate != SAMPLE_RATE:
            divisor = math.gcd(sample_rate, SAMPLE_RATE)
            audio = resample_poly(
                audio, SAMPLE_RATE // divisor, sample_rate // divisor, axis=0
            )
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".wav", delete=False
        ) as temporary:
            converted_path = Path(temporary.name)
        try:
            sf.write(
                converted_path, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16"
            )
            os.link(converted_path, destination)
        finally:
            converted_path.unlink(missing_ok=True)


def _read_recordings(csv_path):
    required = {"id", "composer", "composition", "movement", "seconds"}
    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {', '.join(sorted(missing))}")
        recordings = list(reader)

    seen_ids = set()
    for recording in recordings:
        recording_id = recording["id"].strip()
        if not recording_id or not recording_id.isalnum():
            raise ValueError(f"Invalid recording id: {recording['id']!r}")
        if recording_id in seen_ids:
            raise ValueError(f"Duplicate recording id: {recording_id}")
        seen_ids.add(recording_id)
        recording["id"] = recording_id
        try:
            if float(recording["seconds"]) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid duration for recording {recording_id}: "
                f"{recording['seconds']!r}"
            ) from None
    return recordings


def _read_manifest(manifest_path):
    if not manifest_path.is_file():
        return {}
    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        return {
            row["id"]: row
            for row in csv.DictReader(manifest_file)
            if row.get("id")
        }


def _write_manifest(manifest_path, entries):
    fields = (
        "id",
        "split",
        "archive_identifier",
        "archive_filename",
        "archive_url",
        "title",
        "creator",
    )
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=manifest_path.parent,
        suffix=".csv",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        writer = csv.DictWriter(temporary, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: entry.get(field, "") for field in fields}
            for entry in (entries[key] for key in sorted(entries))
        )
    try:
        os.replace(temporary_path, manifest_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _assign_splits(recordings, seed):
    grouped = defaultdict(list)
    for recording in recordings:
        key = (
            recording.get("source", "").strip(),
            recording["composer"].strip(),
            recording["composition"].strip(),
            recording.get("catalog_name", "").strip(),
        )
        grouped[key].append(recording)

    groups = list(grouped.values())
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)

    targets = {
        split: len(recordings) * ratio for split, ratio in SPLIT_RATIOS.items()
    }
    counts = dict.fromkeys(SPLIT_RATIOS, 0)
    assignments = {}
    for group in groups:
        best_split = min(
            SPLIT_RATIOS,
            key=lambda split: sum(
                (counts[name] + (len(group) if name == split else 0) - targets[name])
                ** 2
                for name in SPLIT_RATIOS
            ),
        )
        counts[best_split] += len(group)
        for recording in group:
            assignments[recording["id"]] = best_split
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the deterministic split sizes without contacting Internet Archive",
    )
    args = parser.parse_args()

    recordings = _read_recordings(args.csv)
    assignments = _assign_splits(recordings, args.seed)
    split_counts = {
        split: sum(assignments[row["id"]] == split for row in recordings)
        for split in SPLIT_RATIOS
    }
    print(
        f"{len(recordings)} morceaux répartis : "
        + ", ".join(f"{split}={count}" for split, count in split_counts.items())
    )
    if args.dry_run:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "archive_sources.csv"
    manifest = _read_manifest(manifest_path)
    failures = []
    metadata_cache = {}
    archive_session = internetarchive.get_session()
    for index, recording in enumerate(recordings, start=1):
        split = assignments[recording["id"]]
        destination = args.output / split / f"{recording['id']}.wav"
        if destination.exists():
            if not destination.is_file():
                failures.append(
                    f"{recording['id']}: destination exists and is not a file: "
                    f"{destination}"
                )
            else:
                print(
                    f"[{index}/{len(recordings)}] Déjà présent, conservé : "
                    f"{destination.name}"
                )
            continue

        print(
            f"[{index}/{len(recordings)}] Recherche : "
            f"{recording['composer']} — {recording['movement']}"
        )
        try:
            items = _search_items(recording, archive_session)
            match = _find_recording(
                recording, items, metadata_cache, archive_session
            )
            if match is None:
                failures.append(
                    f"{recording['id']}: aucun fichier audio correspondant "
                    f"à {recording['movement']!r}"
                )
                continue
            identifier, filename, archive_file = match
            destination.parent.mkdir(parents=True, exist_ok=True)
            _download_audio(archive_file, destination)
            item_identifier = urllib.parse.quote(identifier, safe="")
            manifest[recording["id"]] = {
                "id": recording["id"],
                "split": split,
                "archive_identifier": identifier,
                "archive_filename": filename,
                "archive_url": f"https://archive.org/details/{item_identifier}",
                "title": metadata_cache[identifier].metadata.get("title", ""),
                "creator": metadata_cache[identifier].metadata.get("creator", ""),
            }
            _write_manifest(manifest_path, manifest)
            print(f"  Téléchargé : {destination}")
        except (
            requests.RequestException,
            miniaudio.MiniaudioError,
            OSError,
            RuntimeError,
        ) as error:
            failures.append(f"{recording['id']}: {error}")

    if failures:
        print(
            f"\nÉchec pour {len(failures)} morceau(x) :\n- "
            + "\n- ".join(failures),
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()