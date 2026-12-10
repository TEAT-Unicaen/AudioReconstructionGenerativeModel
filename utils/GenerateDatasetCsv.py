"""Generate the CSV metadata required by the denoiser dataset loader."""

import ast
import csv
import os
import random
import tempfile
from pathlib import Path

import soundfile as sf


SCRIPT_DIR = Path(__file__).resolve().parent
NOISE_DIR = SCRIPT_DIR.parent / "denoiser" / "dataset" / "noise"
OUTPUT_CSV = NOISE_DIR / "info.csv"
SPLITS = ("train", "validation", "test")
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".oga", ".aiff", ".aif"}
SPLIT_SEED = 42


def _recording_segments():
    recordings = {}
    for path in sorted(NOISE_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue

        relative_path = path.relative_to(NOISE_DIR)
        recording = relative_path.parts[0] if len(relative_path.parts) > 1 else "."
        segment = Path(*relative_path.parts[1:]) if recording != "." else relative_path
        recordings.setdefault(recording, []).append(segment)

    if not recordings:
        raise FileNotFoundError(f"No supported audio files found under {NOISE_DIR}")
    return recordings


def _assign_splits(recording_names):
    shuffled = sorted(recording_names)
    random.Random(SPLIT_SEED).shuffle(shuffled)

    count = len(shuffled)
    if count < len(SPLITS):
        raise ValueError(
            f"At least {len(SPLITS)} noise recordings are required to populate "
            f"all splits; found {count}"
        )

    train_count = max(1, int(count * 0.8))
    validation_count = max(1, int(count * 0.1))
    if train_count + validation_count >= count:
        train_count = count - 2
        validation_count = 1

    return {
        **dict.fromkeys(shuffled[:train_count], "train"),
        **dict.fromkeys(
            shuffled[train_count : train_count + validation_count], "validation"
        ),
        **dict.fromkeys(shuffled[train_count + validation_count :], "test"),
    }


def _build_rows():
    recordings = _recording_segments()
    splits = _assign_splits(recordings)
    rows = []

    for recording in sorted(recordings):
        segments = sorted(recordings[recording], key=lambda path: path.as_posix())
        largest_segment = max(
            segments,
            key=lambda segment: (
                sf.info(NOISE_DIR / recording / segment).frames
                / sf.info(NOISE_DIR / recording / segment).samplerate
            ),
        )
        rows.append(
            {
                "recording": recording,
                "segments": repr([segment.as_posix() for segment in segments]),
                "largest_segment": largest_segment.as_posix(),
                "split": splits[recording],
            }
        )
    return rows


def main():
    if not NOISE_DIR.is_dir():
        raise FileNotFoundError(f"Noise dataset directory not found: {NOISE_DIR}")

    rows = _build_rows()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=OUTPUT_CSV.parent,
            suffix=".csv",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer = csv.DictWriter(
                temporary,
                fieldnames=("recording", "segments", "largest_segment", "split"),
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, OUTPUT_CSV)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    split_counts = {
        split: sum(row["split"] == split for row in rows) for split in SPLITS
    }
    print(
        f"Generated {OUTPUT_CSV} with {len(rows)} recordings: "
        + ", ".join(f"{split}={count}" for split, count in split_counts.items())
    )


if __name__ == "__main__":
    main()
