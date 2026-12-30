import logging
from pathlib import Path

import hydra
import numpy as np
import soundfile as sf
import torch
from scipy import signal
from tqdm import tqdm

import unet
from audio_transforms import istft_audio, stft_audio

logger = logging.getLogger(__name__)


def _resolve_checkpoint(experiment_path):
    path = Path(str(experiment_path)).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    checkpoint = path / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"PyTorch checkpoint not found: {checkpoint}. "
            "Convert the original TensorFlow weights from Eloi Moliner's `denoising-historical-recordings` project first with "
            "`python convert_tf_checkpoint.py --source-repo PATH_TO_ORIGINAL_REPOSITORY`."
        )
    return checkpoint


def _predict_segment(model, segment, args, device):
    audio = torch.from_numpy(segment).to(device=device, dtype=torch.float32).unsqueeze(0)
    spectrogram = stft_audio(
        audio,
        int(args.stft.win_size),
        int(args.stft.hop_size),
        pad_end=True,
    )
    outputs = model(spectrogram)
    prediction = outputs[0] if isinstance(outputs, tuple) else outputs
    denoised = istft_audio(
        prediction,
        int(args.stft.win_size),
        int(args.stft.hop_size),
        length=len(segment),
    )[0]
    return denoised.cpu().numpy()


def run(args):
    audio_path = Path(str(args.inference.audio)).expanduser()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Input audio not found: {audio_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = unet.build_model_denoise(args.unet).to(device)
    checkpoint_path = _resolve_checkpoint(args.path_experiment)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    audio, sample_rate = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != int(args.fs):
        logger.info("Resampling audio from %d Hz to %d Hz", sample_rate, args.fs)
        audio = signal.resample(
            audio, int(round(len(audio) * int(args.fs) / sample_rate))
        ).astype(np.float32)

    if len(audio) == 0:
        raise ValueError(f"Input audio is empty: {audio_path}")

    segment_size = int(args.fs) * 5
    overlap_size = 2048
    stride = segment_size - overlap_size
    denoised = np.zeros_like(audio, dtype=np.float64)
    residual = np.zeros_like(audio, dtype=np.float64)
    weights = np.zeros_like(audio, dtype=np.float64)

    with torch.no_grad():
        for start in tqdm(
            range(0, len(audio), stride), desc="Denoising audio"
        ):
            end = min(start + segment_size, len(audio))
            segment = np.zeros(segment_size, dtype=np.float32)
            segment[: end - start] = audio[start:end]
            restored = _predict_segment(model, segment, args, device)
            restored_residual = segment - restored

            chunk_weights = np.ones(segment_size, dtype=np.float64)
            if start > 0:
                fade_size = min(overlap_size, end - start)
                chunk_weights[:fade_size] = np.linspace(
                    0, 1, fade_size, endpoint=False
                )
            if end < len(audio):
                fade_size = min(overlap_size, end - start)
                chunk_weights[-fade_size:] = np.linspace(
                    1, 0, fade_size, endpoint=False
                )

            valid_length = end - start
            denoised[start:end] += restored[:valid_length] * chunk_weights[:valid_length]
            residual[start:end] += (
                restored_residual[:valid_length] * chunk_weights[:valid_length]
            )
            weights[start:end] += chunk_weights[:valid_length]

    if np.any(weights == 0):
        raise RuntimeError("Audio overlap-add left samples without a weight")
    denoised = (denoised / weights).astype(np.float32)
    residual = (residual / weights).astype(np.float32)

    output_rate = int(args.fs)
    output_dir = args.inference.output_dir
    if output_dir is None:
        output_dir = audio_path.parent
    else:
        output_dir = Path(str(output_dir)).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_dir / f"{audio_path.stem}_denoised.wav"), denoised, output_rate)
    if args.inference.save_noisy_input:
        noisy_input_dir = output_dir / "noisy_input"
        noisy_input_dir.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(noisy_input_dir / f"{audio_path.stem}_noisy_input.wav"),
            audio,
            output_rate,
        )
    if args.inference.save_residual:
        residual_dir = output_dir / "residual"
        residual_dir.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(residual_dir / f"{audio_path.stem}_residual.wav"),
            residual,
            output_rate,
        )


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(args):
    run(args)


if __name__ == "__main__":
    main()
