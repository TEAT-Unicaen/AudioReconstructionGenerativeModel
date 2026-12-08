import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent

def ExtractCleanNoiseSegments(raw_audio, denoised_audio, sr, chunk_sec=2.0, music_threshold_db=-28.0,):
    """Calculates the residual noise (raw - denoised), then extracts segments of pure noise where the musical signal is almost zero (silences, intros, ends of records) to avoid musical leakage."""

    # Strict alignment of the two signals
    min_len = min(len(raw_audio), len(denoised_audio))
    raw_audio = raw_audio[:min_len]
    denoised_audio = denoised_audio[:min_len]

    # Compute the residual noise
    residual_noise = raw_audio - denoised_audio

    chunk_samples = int(chunk_sec * sr)
    num_chunks = min_len // chunk_samples

    # Compute the global RMS of the denoised audio to use as a reference for energy
    global_music_rms = np.sqrt(np.mean(denoised_audio**2)) + 1e-8
    valid_noise_chunks = []

    for i in range(num_chunks):
        start = i * chunk_samples
        end = start + chunk_samples

        music_chunk = denoised_audio[start:end]
        noise_chunk = residual_noise[start:end]

        chunk_music_rms = np.sqrt(np.mean(music_chunk**2)) + 1e-8
        relative_db = 20 * np.log10(chunk_music_rms / global_music_rms)

        # If the musical energy in this segment is below the threshold (e.g., -28 dB below the average),
        # it's a lead-in/lead-out silence or a pause: the residual is pure noise.
        if relative_db < music_threshold_db:
            valid_noise_chunks.append(noise_chunk)

    return valid_noise_chunks


def BatchExtractNoise(input_dir, output_noise_dir, temp_denoised_dir="./temp_denoised", ckpt_path=None, target_sr=44100, keep_full_residual=False, denoiser_dir=None,):
    """Mass treatment of a folder of 78T archives to extract pure surface noise segments (2s each) using the denoiser model from Eloi Moliner.

    Parameters:
        input_dir          : Folder containing the 78T archives (WAV, FLAC, MP3, OGG)
        output_noise_dir   : Folder where the pure noise WAVs will be saved
        temp_denoised_dir  : Temporary folder for intermediate denoised files
        ckpt_path          : Optional TensorFlow checkpoint prefix or directory
        target_sr          : Target sample rate for the output WAVs (default: 44100 Hz)
        keep_full_residual : If True, saves the full residual (raw - denoised) for each archive, but can maybe contain musical leakage. If False, only saves the extracted pure noise segments.
        denoiser_dir       : Denoiser repository directory; defaults to its sibling next to the audio folder
    """
    if denoiser_dir is None:
        denoiser_root = SCRIPT_DIR.parents[1] / "denoising-historical-recordings"
    else:
        denoiser_root = Path(denoiser_dir).expanduser().resolve()

    inference_script = denoiser_root / "inference.py"
    if not inference_script.is_file():
        raise FileNotFoundError(
            f"Denoiser inference script not found: {inference_script}"
        )

    if ckpt_path is None:
        checkpoint_prefix = (
            denoiser_root / "experiments" / "trained_model" / "checkpoint"
        )
    else:
        checkpoint_path = Path(ckpt_path).expanduser().resolve()
        if checkpoint_path.is_dir():
            checkpoint_prefix = checkpoint_path / "checkpoint"
        elif checkpoint_path.suffix == ".index":
            checkpoint_prefix = checkpoint_path.with_suffix("")
        else:
            checkpoint_prefix = checkpoint_path

    checkpoint_index = Path(f"{checkpoint_prefix}.index")
    checkpoint_data = list(
        checkpoint_prefix.parent.glob(f"{checkpoint_prefix.name}.data-*")
    )
    if not checkpoint_index.is_file() or not checkpoint_data:
        raise FileNotFoundError(
            "TensorFlow checkpoint not found or incomplete. Expected "
            f"{checkpoint_index} and its matching .data-* file."
        )

    path_experiment = Path(
        os.path.relpath(checkpoint_prefix.parent, denoiser_root)
    ).as_posix()
    input_dir = Path(input_dir).expanduser().resolve()
    output_noise_dir = Path(output_noise_dir).expanduser().resolve()
    temp_denoised_dir = Path(temp_denoised_dir).expanduser().resolve()
    output_noise_dir.mkdir(parents=True, exist_ok=True)
    temp_denoised_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        audio_file
        for extension in ("*.wav", "*.flac")
        for audio_file in input_dir.glob(extension)
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio files found in {input_dir}")

    print(
        f"Treatment of {len(audio_files)} to extract pure noise segments ..."
    )

    total_segments_saved = 0

    for file_path in tqdm(audio_files, desc="Processing files"):
        base_name = file_path.stem
        raw_mono_path = temp_denoised_dir / f"{base_name}_raw.wav"
        denoised_path = temp_denoised_dir / f"{base_name}_raw_denoised.wav"
        inference_outputs = (
            raw_mono_path.with_name(f"{raw_mono_path.stem}_noisy_input.wav"),
            raw_mono_path.with_name(f"{raw_mono_path.stem}_residual.wav"),
        )

        # Convert to mono and resample to target sample rate
        audio, sr = sf.read(file_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != target_sr:
            num_samples = int(len(audio) * target_sr / sr)
            audio = signal.resample(audio, num_samples)

        sf.write(str(raw_mono_path), audio, target_sr, subtype="PCM_24")

        # inference.py takes Hydra overrides and writes <input>_denoised.wav.
        cmd = [
            sys.executable,
            str(inference_script),
            f"inference.audio={json.dumps(raw_mono_path.as_posix())}",
            f"path_experiment={json.dumps(path_experiment)}",
        ]

        try:
            subprocess.run(
                cmd,
                cwd=str(denoiser_root),
                check=True,
                capture_output=True,
                text=True,
            )
            if not denoised_path.is_file():
                raise FileNotFoundError(
                    f"Inference completed without creating {denoised_path}"
                )
            denoised_audio, _ = sf.read(str(denoised_path))
        except subprocess.CalledProcessError as error:
            print(f"\n[Erreur] Denoising failed for {base_name}, file ignored.")
            if error.stdout:
                print("Inference stdout:")
                print(error.stdout.rstrip())
            if error.stderr:
                print("Inference stderr:")
                print(error.stderr.rstrip())
            continue
        finally:
            for temporary_file in (
                raw_mono_path,
                denoised_path,
                *inference_outputs,
            ):
                temporary_file.unlink(missing_ok=True)

        # Ensure the denoised audio is mono
        if denoised_audio.ndim > 1:
            denoised_audio = np.mean(denoised_audio, axis=1)

        # If requested, save the full residual (raw - denoised) for each archive, but it may contain musical leakage.
        if keep_full_residual:
            min_len = min(len(audio), len(denoised_audio))
            full_res = audio[:min_len] - denoised_audio[:min_len]
            sf.write(
                str(output_noise_dir / f"{base_name}_full_residual.wav"),
                full_res,
                target_sr,
                subtype="PCM_24",
            )

        # Extract clean noise segments from the residual
        clean_chunks = ExtractCleanNoiseSegments(
            audio,
            denoised_audio,
            target_sr,
            chunk_sec=2.0,
            music_threshold_db=-28.0,
        )

        if clean_chunks:
            # Concatenate the clean noise segments and save them as a single WAV file
            concatenated_noise = np.concatenate(clean_chunks)
            sf.write(
                str(output_noise_dir / f"{base_name}_pure_noise.wav"),
                concatenated_noise,
                target_sr,
                subtype="PCM_24",
            )
            total_segments_saved += len(clean_chunks)

    print(
        f"\nFinished ! {total_segments_saved} clean noise segments saved to '{output_noise_dir}'."
    )


if __name__ == "__main__":
    BatchExtractNoise(
        input_dir=SCRIPT_DIR / "78rpmRawArchives",
        output_noise_dir=SCRIPT_DIR / "noiseSnippets",
        temp_denoised_dir=SCRIPT_DIR / "temp_denoised",
        target_sr=44100,
        keep_full_residual=False,
    )