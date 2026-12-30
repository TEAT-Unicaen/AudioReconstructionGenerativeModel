"""Generate CSV manifests for the prepared audio dataset."""

import argparse
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_READY_DIR = PROJECT_ROOT / "data" / "ready_for_training"
AUDIO_EXTENSIONS = frozenset({".flac", ".wav", ".aiff", ".aif"})
PAIRED_COLUMNS = ("chemin_X_synth", "chemin_Y_target", "label_78t")
UNPAIRED_COLUMNS = ("chemin_X_real",)


def _audio_files(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def _index_by_track(directory):
    files = _audio_files(directory)
    indexed = {}
    for path in files:
        key = path.relative_to(directory).with_suffix("").as_posix().casefold()
        if key in indexed:
            raise ValueError(f"More than one audio file matches track {key!r} in {directory}")
        indexed[key] = path
    return indexed


def _paired_rows(ready_dir, split):
    split_dir = ready_dir / f"paired_{split}"
    synth_dir = split_dir / "X_synth"
    target_dir = split_dir / "Y_target"
    synth_files = _index_by_track(synth_dir)
    target_files = _index_by_track(target_dir)

    missing_targets = synth_files.keys() - target_files.keys()
    extra_targets = target_files.keys() - synth_files.keys()
    if missing_targets or extra_targets:
        details = []
        if missing_targets:
            details.append(f"missing targets for {sorted(missing_targets)}")
        if extra_targets:
            details.append(f"targets without inputs {sorted(extra_targets)}")
        raise ValueError(f"Unmatched paired_{split} files: {'; '.join(details)}")

    return [
        {
            "chemin_X_synth": synth_files[key].relative_to(ready_dir).as_posix(),
            "chemin_Y_target": target_files[key].relative_to(ready_dir).as_posix(),
            "label_78t": 1,
        }
        for key in sorted(synth_files)
    ]


def _write_manifests(output_dir, name, columns, rows):
    csv_path = output_dir / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def GenerateManifests(ready_dir=DEFAULT_READY_DIR):
    """Write train/validation paired and real unpaired manifests under ready_dir."""
    ready_dir = Path(ready_dir)
    train_rows = _paired_rows(ready_dir, "train")
    validation_rows = _paired_rows(ready_dir, "val")

    train_tracks = {
        Path(*Path(row["chemin_X_synth"]).parts[2:])
        .with_suffix("")
        .as_posix()
        .casefold()
        for row in train_rows
    }
    validation_tracks = {
        Path(*Path(row["chemin_X_synth"]).parts[2:])
        .with_suffix("")
        .as_posix()
        .casefold()
        for row in validation_rows
    }
    overlap = train_tracks & validation_tracks
    if overlap:
        raise ValueError(
            f"Train and validation contain the same tracks: {sorted(overlap)}"
        )

    unpaired_dir = ready_dir / "unpaired_real" / "X_real"
    unpaired_rows = [
        {"chemin_X_real": path.relative_to(ready_dir).as_posix()}
        for path in _audio_files(unpaired_dir)
    ]

    _write_manifests(ready_dir, "train_paired", PAIRED_COLUMNS, train_rows)
    _write_manifests(ready_dir, "val_paired", PAIRED_COLUMNS, validation_rows)
    _write_manifests(ready_dir, "train_unpaired", UNPAIRED_COLUMNS, unpaired_rows)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ready-dir",
        type=Path,
        default=DEFAULT_READY_DIR,
        help="Prepared dataset directory (default: data/ready_for_training)",
    )
    parsed_args = parser.parse_args(arguments)

    try:
        GenerateManifests(parsed_args.ready_dir)
    except (OSError, ValueError) as error:
        print(f"Manifest generation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
