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


def GetAudioFiles(root):
    """Recursively find all audio files under the given root directory, filtering by supported extensions."""
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def GetRelativeKey(path, root):
    """Generate a relative key for the given path with respect to the root directory, normalized for case and without file extension."""
    return path.relative_to(root).with_suffix("").as_posix().casefold()


def GetCleanTargets():
    """Load clean target audio files from the modern_clean directory, ensuring unique keys for each target."""
    cleanTargets = {}
    for path in GetAudioFiles(MODERN_CLEAN_DIR):
        key = GetRelativeKey(path, MODERN_CLEAN_DIR)
        if key in cleanTargets:
            raise ValueError(f"More than one clean target matches {key!r}")
        cleanTargets[key] = path
    return cleanTargets


def AssignValidationTracks(paths, root, validationFraction):
    """Split tracks for validation deterministically based on their relative paths."""
    if not 0.10 <= validationFraction <= 0.15:
        raise ValueError("--validation-fraction must be between 0.10 and 0.15")

    ordered = sorted(
        paths,
        key=lambda path: hashlib.sha256(
            f"{VALIDATION_SEED}:{GetRelativeKey(path, root)}".encode("utf-8")
        ).digest(),
    )
    if not ordered:
        return {}
    trackCount = len(ordered)
    validationCount = min(
        range(trackCount + 1),
        key=lambda count: (
            max(0.10 - count / trackCount, count / trackCount - 0.15, 0.0),
            abs(count / trackCount - validationFraction),
            count,
        ),
    )
    validation = set(ordered[:validationCount])
    return {
        path: "validation" if path in validation else "train"
        for path in paths
    }


def RunInference(inputPath, outputPath):
    """Run the denoiser inference script on the given input audio file, saving the output to the specified path."""
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(INFERENCE_SCRIPT),
        f'inference.audio="{inputPath.as_posix()}"',
        f'inference.output_dir="{outputPath.parent.as_posix()}"',
        "inference.save_noisy_input=false",
        "inference.save_residual=false",
    ]
    subprocess.run(command, cwd=INFERENCE_SCRIPT.parent, check=True)
    denoisedPath = outputPath.parent / f"{inputPath.stem}_denoised.wav"
    if not denoisedPath.is_file():
        raise FileNotFoundError(
            f"Denoiser did not create its expected output: {denoisedPath}"
        )
    denoisedPath.replace(outputPath)


def WriteAlignedTarget(cleanPath, denoisedPath, targetPath):
    """Align the clean target audio with the denoised audio, resampling and trimming/padding as necessary, and write the result to the target path."""
    clean, sourceRate = sf.read(cleanPath, dtype="float32")
    if clean.ndim > 1:
        clean = np.mean(clean, axis=1)
    if len(clean) == 0:
        raise ValueError(f"Clean target is empty: {cleanPath}")

    denoisedInfo = sf.info(denoisedPath)
    targetRate = denoisedInfo.samplerate
    if sourceRate != targetRate:
        divisor = math.gcd(sourceRate, targetRate)
        clean = signal.resample_poly(
            clean,
            targetRate // divisor,
            sourceRate // divisor,
        )
    targetFrames = denoisedInfo.frames
    if len(clean) < targetFrames:
        clean = np.pad(clean, (0, targetFrames - len(clean)))
    else:
        clean = clean[:targetFrames]

    targetPath.parent.mkdir(parents=True, exist_ok=True)
    sf.write(targetPath, clean, targetRate, subtype="PCM_24")


def PrepareSynthetic(validationFraction):
    """Prepare synthetic degraded audio and corresponding clean targets for training and validation, ensuring alignment and saving to the ready directory."""
    cleanTargets = GetCleanTargets()
    degradedFiles = GetAudioFiles(SYNTHETIC_DEGRADED_DIR)
    if not degradedFiles:
        raise FileNotFoundError(
            f"No synthetic degraded audio found under {SYNTHETIC_DEGRADED_DIR}"
        )

    missing = [
        path
        for path in degradedFiles
        if GetRelativeKey(path, SYNTHETIC_DEGRADED_DIR) not in cleanTargets
    ]
    if missing:
        names = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"Synthetic tracks need matching clean targets; missing targets for: "
            f"{names}"
        )

    splits = AssignValidationTracks(
        degradedFiles, SYNTHETIC_DEGRADED_DIR, validationFraction
    )
    for degradedPath in degradedFiles:
        relative = degradedPath.relative_to(SYNTHETIC_DEGRADED_DIR)
        split = splits[degradedPath]
        xPath = (
            READY_DIR
            / f"paired_{split}"
            / "X_synth"
            / relative.with_suffix(".wav")
        )
        yPath = (
            READY_DIR
            / f"paired_{split}"
            / "Y_target"
            / relative.with_suffix(".wav")
        )
        RunInference(degradedPath, xPath)
        WriteAlignedTarget(
            cleanTargets[GetRelativeKey(degradedPath, SYNTHETIC_DEGRADED_DIR)],
            xPath,
            yPath,
        )


def PrepareReal():
    """Prepare real 78 rpm audio for inference, saving the denoised output to the ready directory."""
    realFiles = GetAudioFiles(REAL_78RPM_DIR)
    if not realFiles:
        raise FileNotFoundError(f"No real 78 rpm audio found under {REAL_78RPM_DIR}")

    for realPath in realFiles:
        relative = realPath.relative_to(REAL_78RPM_DIR)
        outputPath = (
            READY_DIR / "unpaired_real" / "X_real" / relative.with_suffix(".wav")
        )
        RunInference(realPath, outputPath)


def Main(arguments=None):
    argumentParser = argparse.ArgumentParser(description=__doc__)
    argumentParser.add_argument(
        "--validation-fraction",
        dest="validationFraction",
        type=float,
        default=0.15,
        help="Fraction of complete synthetic tracks held out for validation (0.10-0.15)",
    )
    parsedArgs = argumentParser.parse_args(arguments)

    try:
        PrepareSynthetic(parsedArgs.validationFraction)
        PrepareReal()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(Main())
