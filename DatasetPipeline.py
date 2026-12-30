"""Prepare denoised paired and unpaired audio into the data directory."""

import argparse
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
MODERN_CLEAN_DIR = DATA_ROOT / "raw" / "modern_clean"
REAL_78RPM_DIR = DATA_ROOT / "raw" / "real_78rpm"
SYNTHETIC_DEGRADED_DIR = DATA_ROOT / "intermediate" / "modern_degraded_noisy"
READY_DIR = DATA_ROOT / "ready_for_training"
INFERENCE_SCRIPT = PROJECT_ROOT / "denoiser" / "inference.py"
AUDIO_EXTENSIONS = {".flac", ".wav", ".mp3", ".ogg", ".oga", ".aiff", ".aif"}
VALIDATION_SEED = 42


def _audio_files(root):
    """Recursively find all audio files under the given root directory, filtering by supported extensions."""
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def _relative_key(path, root):
    """Generate a relative key for the given path with respect to the root directory, normalized for case and without file extension."""
    return path.relative_to(root).with_suffix("").as_posix().casefold()


def _clean_targets():
    """Load clean target audio files from the modern_clean directory, ensuring unique keys for each target."""
    targets = {}
    for path in _audio_files(MODERN_CLEAN_DIR):
        key = _relative_key(path, MODERN_CLEAN_DIR)
        if key in targets:
            raise ValueError(f"More than one clean target matches {key!r}")
        targets[key] = path
    return targets


def _validation_tracks(paths, root, validation_fraction):
    """Determine which tracks should be used for validation based on a hash of their relative paths, ensuring the fract of validation tracks is in the specified range."""
    if not 0.10 <= validation_fraction <= 0.15:
        raise ValueError("--validation-fraction must be between 0.10 and 0.15")

    ordered = sorted(
        paths,
        key=lambda path: hashlib.sha256(
            f"{VALIDATION_SEED}:{_relative_key(path, root)}".encode("utf-8")
        ).digest(),
    )
    if not ordered:
        return {}
    track_count = len(ordered)
    validation_count = min(
        range(track_count + 1),
        key=lambda count: (
            max(0.10 - count / track_count, count / track_count - 0.15, 0.0),
            abs(count / track_count - validation_fraction),
            count,
        ),
    )
    validation = set(ordered[:validation_count])
    return {
        path: "validation" if path in validation else "train"
        for path in paths
    }


def _run_inference(input_path, output_path):
    """Run the denoiser inference script on the given input audio file, saving the output to the specified path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(INFERENCE_SCRIPT),
        f'inference.audio="{input_path.as_posix()}"',
        f'inference.output_dir="{output_path.parent.as_posix()}"',
        "inference.save_noisy_input=false",
        "inference.save_residual=false",
    ]
    subprocess.run(command, cwd=INFERENCE_SCRIPT.parent, check=True)
    denoised_path = output_path.parent / f"{input_path.stem}_denoised.wav"
    if not denoised_path.is_file():
        raise FileNotFoundError(
            f"Denoiser did not create its expected output: {denoised_path}"
        )
    denoised_path.replace(output_path)


def _write_aligned_target(clean_path, denoised_path, target_path):
    """Align the clean target audio with the denoised audio, resampling and trimming/padding as necessary, and write the result to the target path."""
    clean, source_rate = sf.read(clean_path, dtype="float32")
    if clean.ndim > 1:
        clean = np.mean(clean, axis=1)
    if len(clean) == 0:
        raise ValueError(f"Clean target is empty: {clean_path}")

    denoised_info = sf.info(denoised_path)
    target_rate = denoised_info.samplerate
    if source_rate != target_rate:
        divisor = math.gcd(source_rate, target_rate)
        clean = signal.resample_poly(
            clean,
            target_rate // divisor,
            source_rate // divisor,
        )
    target_frames = denoised_info.frames
    if len(clean) < target_frames:
        clean = np.pad(clean, (0, target_frames - len(clean)))
    else:
        clean = clean[:target_frames]

    target_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target_path, clean, target_rate, subtype="PCM_24")


def _prepare_synthetic(validation_fraction):
    """Prepare synthetic degraded audio and corresponding clean targets for training and validation, ensuring alignment and saving to the ready directory."""
    clean_targets = _clean_targets()
    degraded_files = _audio_files(SYNTHETIC_DEGRADED_DIR)
    if not degraded_files:
        raise FileNotFoundError(
            f"No synthetic degraded audio found under {SYNTHETIC_DEGRADED_DIR}"
        )

    missing = [
        path
        for path in degraded_files
        if _relative_key(path, SYNTHETIC_DEGRADED_DIR) not in clean_targets
    ]
    if missing:
        names = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"Synthetic tracks need matching clean targets; missing targets for: "
            f"{names}"
        )

    splits = _validation_tracks(
        degraded_files, SYNTHETIC_DEGRADED_DIR, validation_fraction
    )
    for degraded_path in degraded_files:
        relative = degraded_path.relative_to(SYNTHETIC_DEGRADED_DIR)
        split = splits[degraded_path]
        x_path = (
            READY_DIR
            / f"paired_{split}"
            / "X_synth"
            / relative.with_suffix(".wav")
        )
        y_path = (
            READY_DIR
            / f"paired_{split}"
            / "Y_target"
            / relative.with_suffix(".wav")
        )
        _run_inference(degraded_path, x_path)
        _write_aligned_target(
            clean_targets[_relative_key(degraded_path, SYNTHETIC_DEGRADED_DIR)],
            x_path,
            y_path,
        )


def _prepare_real():
    """Prepare real 78 rpm audio for inference, saving the denoised output to the ready directory."""
    real_files = _audio_files(REAL_78RPM_DIR)
    if not real_files:
        raise FileNotFoundError(f"No real 78 rpm audio found under {REAL_78RPM_DIR}")

    for real_path in real_files:
        relative = real_path.relative_to(REAL_78RPM_DIR)
        output_path = (
            READY_DIR / "unpaired_real" / "X_real" / relative.with_suffix(".wav")
        )
        _run_inference(real_path, output_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
        help="Fraction of complete synthetic tracks held out for validation (0.10-0.15)",
    )
    args = parser.parse_args(argv)

    try:
        _prepare_synthetic(args.validation_fraction)
        _prepare_real()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
