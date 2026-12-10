"""Download the clean recordings listed in clean_music_metadata.csv."""

import csv
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import internetarchive
import miniaudio
import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = SCRIPT_DIR / "src" / "csv" / "clean_music_metadata.csv"
DEFAULT_OUTPUT = SCRIPT_DIR.parent / "denoiser" / "dataset" / "music"
SPLITS = ("train", "validation", "test")
SAMPLE_RATE = 44100
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".oga", ".aiff", ".aif", ".mp3"}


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
                request_kwargs={"timeout": 30},
                max_retries=3,
            )
        )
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
    valid_items = []
    for item in items:
        if not isinstance(item, dict) or not item.get("identifier"):
            print(
                "  Résultat Archive.org ignoré : champ identifier absent",
                file=sys.stderr,
            )
            continue
        valid_items.append(item)

    items = sorted(
        valid_items,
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
                        archive_file,
                    )
                )
        except (requests.RequestException, OSError, RuntimeError) as error:
            print(
                f"  Metadata indisponible pour {item.get('identifier', '?')}: {error}",
                file=sys.stderr,
            )

    if not candidates:
        return None
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    score, identifier, archive_file = candidates[0]
    if score < 0.5:
        return None
    return identifier, archive_file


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
    required = {
        "id",
        "composer",
        "composition",
        "movement",
        "seconds",
        "split",
    }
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
        split = recording["split"].strip()
        if split not in SPLITS:
            raise ValueError(
                f"Invalid split for recording {recording_id}: {split!r}; "
                f"expected one of {', '.join(SPLITS)}"
            )
        recording["split"] = split
        try:
            if float(recording["seconds"]) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid duration for recording {recording_id}: "
                f"{recording['seconds']!r}"
            ) from None
    return recordings


def main():
    recordings = _read_recordings(DEFAULT_CSV)
    split_counts = {
        split: sum(row["split"] == split for row in recordings)
        for split in SPLITS
    }
    print(
        f"Répartition du CSV ({len(recordings)} morceaux) : "
        + ", ".join(f"{split}={count}" for split, count in split_counts.items())
    )

    DEFAULT_OUTPUT.mkdir(parents=True, exist_ok=True)
    failures = []
    metadata_cache = {}
    archive_session = internetarchive.get_session()
    with tqdm(
        total=len(recordings),
        desc="Internet Archive",
        unit="morceau",
        dynamic_ncols=True,
        maxinterval=2,
    ) as progress:
        for recording in recordings:
            recording_id = recording["id"]
            split = recording["split"]
            destination = DEFAULT_OUTPUT / split / f"{recording_id}.wav"
            if destination.exists():
                if not destination.is_file():
                    failures.append(
                        f"{recording_id}: destination exists and is not a file: "
                        f"{destination}"
                    )
                else:
                    progress.set_postfix_str(
                        f"{recording_id}: déjà présent", refresh=True
                    )
                progress.update(1)
                continue

            progress.set_postfix_str(f"{recording_id}: recherche", refresh=True)
            try:
                items = _search_items(recording, archive_session)
                progress.set_postfix_str(
                    f"{recording_id}: analyse de {len(items)} résultats",
                    refresh=True,
                )
                match = _find_recording(
                    recording, items, metadata_cache, archive_session
                )
                if match is None:
                    failures.append(
                        f"{recording_id}: aucun fichier audio correspondant "
                        f"à {recording['movement']!r}"
                    )
                    continue
                identifier, archive_file = match
                destination.parent.mkdir(parents=True, exist_ok=True)
                progress.set_postfix_str(
                    f"{recording_id}: téléchargement", refresh=True
                )
                _download_audio(archive_file, destination)
            except (
                requests.RequestException,
                miniaudio.MiniaudioError,
                OSError,
                RuntimeError,
            ) as error:
                failures.append(f"{recording_id}: {error}")
            finally:
                progress.update(1)

    if failures:
        print(
            f"\nÉchec pour {len(failures)} morceau(x) :\n- "
            + "\n- ".join(failures),
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()