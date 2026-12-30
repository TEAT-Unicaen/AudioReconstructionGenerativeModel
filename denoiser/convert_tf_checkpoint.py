import argparse
import importlib
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import yaml

import unet

logger = logging.getLogger(__name__)


def _keras_convolutions(model, tf):
    convolution_types = (tf.keras.layers.Conv2D, tf.keras.layers.Conv2DTranspose)
    seen = set()
    layers = []
    for layer in model._flatten_layers(include_self=False, recursive=True):
        if (
            isinstance(layer, convolution_types)
            and layer.weights
            and id(layer) not in seen
        ):
            layers.append(layer)
            seen.add(id(layer))
    return layers


def _torch_convolutions(model):
    convolution_types = (nn.Conv2d, nn.ConvTranspose2d)
    return [
        (name, layer)
        for name, layer in model.named_modules()
        if isinstance(layer, convolution_types)
    ]


def _convert_kernel(kernel, target_layer):
    converted = np.transpose(kernel, (3, 2, 0, 1))
    return torch.as_tensor(
        np.ascontiguousarray(converted),
        dtype=target_layer.weight.dtype,
        device=target_layer.weight.device,
    )


def copy_keras_weights(source_model, target_model, tf):
    source_layers = _keras_convolutions(source_model, tf)
    target_layers = _torch_convolutions(target_model)
    if len(source_layers) != len(target_layers):
        raise ValueError(
            "Convolution layer count differs: "
            f"TensorFlow={len(source_layers)}, PyTorch={len(target_layers)}"
        )

    mapping = []
    with torch.no_grad():
        for source_layer, (target_name, target_layer) in zip(
            source_layers, target_layers
        ):
            source_is_transposed = isinstance(
                source_layer, tf.keras.layers.Conv2DTranspose
            )
            target_is_transposed = isinstance(target_layer, nn.ConvTranspose2d)
            if source_is_transposed != target_is_transposed:
                raise ValueError(
                    f"Convolution type mismatch for TensorFlow layer "
                    f"{source_layer.name!r} and PyTorch layer {target_name!r}"
                )

            weights = source_layer.get_weights()
            if len(weights) != 2 or target_layer.bias is None:
                raise ValueError(
                    f"Expected a kernel and bias for layer {source_layer.name!r}"
                )
            kernel = _convert_kernel(weights[0], target_layer)
            bias = torch.as_tensor(
                weights[1],
                dtype=target_layer.bias.dtype,
                device=target_layer.bias.device,
            )
            if kernel.shape != target_layer.weight.shape:
                raise ValueError(
                    f"Kernel shape mismatch for TensorFlow layer "
                    f"{source_layer.name!r} and PyTorch layer {target_name!r}: "
                    f"{tuple(kernel.shape)} != {tuple(target_layer.weight.shape)}"
                )
            if bias.shape != target_layer.bias.shape:
                raise ValueError(
                    f"Bias shape mismatch for TensorFlow layer "
                    f"{source_layer.name!r} and PyTorch layer {target_name!r}"
                )

            target_layer.weight.copy_(kernel)
            target_layer.bias.copy_(bias)
            mapping.append((source_layer.name, target_name))
    return mapping


def _load_tensorflow_model(source_repo, config_path, checkpoint_path, tf):
    model_path = source_repo / "unet.py"
    spec = importlib.util.spec_from_file_location("historical_tf_unet", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load TensorFlow model from {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    args = SimpleNamespace(**config["unet"])
    model = module.build_model_denoise(unet_args=args)
    model(tf.zeros((1, 64, args.f_dim, 2), dtype=tf.float32))
    model.load_weights(str(checkpoint_path))
    return model, args, config


def _check_output_parity(
    source_model, target_model, frequency_dim, config, verification_audio, tf
):
    frame_length = int(config["stft"]["win_size"])
    hop_length = int(config["stft"]["hop_size"])
    frame_count = 128
    if verification_audio is None:
        input_nhwc = np.zeros((1, frame_count, frequency_dim, 2), np.float32)
    else:
        import soundfile as sf

        audio, sample_rate = sf.read(verification_audio, dtype="float32")
        if sample_rate != int(config["fs"]):
            raise ValueError(
                f"Verification audio must be {config['fs']} Hz, got {sample_rate} Hz"
            )
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        frame_audio_length = frame_length + (frame_count - 1) * hop_length
        if len(audio) < frame_audio_length:
            audio = np.pad(audio, (0, frame_audio_length - len(audio)))
        spectrum = tf.signal.stft(
            audio[:frame_audio_length],
            frame_length=frame_length,
            frame_step=hop_length,
            window_fn=tf.signal.hamming_window,
            pad_end=False,
        )
        input_nhwc = tf.stack(
            (tf.math.real(spectrum), tf.math.imag(spectrum)), axis=-1
        ).numpy()[None, ...]

    source_outputs = source_model(input_nhwc)
    with torch.no_grad():
        target_outputs = target_model(
            torch.from_numpy(input_nhwc).permute(0, 3, 1, 2).contiguous()
        )

    if not isinstance(source_outputs, (tuple, list)):
        source_outputs = [source_outputs]
    if not isinstance(target_outputs, (tuple, list)):
        target_outputs = [target_outputs]
    if len(source_outputs) != len(target_outputs):
        raise RuntimeError(
            "Model output count differs: "
            f"TensorFlow={len(source_outputs)}, PyTorch={len(target_outputs)}"
        )

    for index, (source_output, target_output) in enumerate(
        zip(source_outputs, target_outputs), start=1
    ):
        source_array = source_output.numpy().transpose(0, 3, 1, 2)
        target_array = target_output.cpu().numpy()
        if source_array.shape != target_array.shape:
            raise RuntimeError(
                f"Output {index} shape differs: TensorFlow={source_array.shape}, "
                f"PyTorch={target_array.shape}"
            )
        if not np.isfinite(target_array).all() or not np.isfinite(source_array).all():
            raise RuntimeError(f"Output {index} contains non-finite values")
        if verification_audio is not None:
            rmse = float(np.sqrt(np.mean((target_array - source_array) ** 2)))
            reference_rms = float(np.sqrt(np.mean(source_array**2)))
            normalized_rmse = rmse / max(reference_rms, 1e-8)
            logger.info(
                "Output %d normalized RMSE on verification audio: %.2f%%",
                index,
                100 * normalized_rmse,
            )
            if normalized_rmse > 0.05:
                raise RuntimeError(
                    f"Output {index} differs too much between TensorFlow and "
                    f"PyTorch (normalized RMSE {normalized_rmse:.2%})"
                )
        else:
            logger.info("Output %d shape and finiteness check passed", index)


def convert(
    source_checkpoint, output_path, source_repo, config_path, verification_audio
):
    if not (source_repo / "unet.py").is_file():
        raise FileNotFoundError(
            f"Original TensorFlow model not found: {source_repo / 'unet.py'}"
        )
    if not config_path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {config_path}")
    if not Path(str(source_checkpoint) + ".index").is_file():
        raise FileNotFoundError(
            f"TensorFlow checkpoint index not found: {source_checkpoint}.index"
        )

    try:
        tf = importlib.import_module("tensorflow")
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required only for this one-time conversion. "
            "Install the TensorFlow version used by the source project, then retry."
        ) from exc

    source_model, args, config = _load_tensorflow_model(
        source_repo, config_path, source_checkpoint, tf
    )
    target_model = unet.build_model_denoise(args).cpu()
    mapping = copy_keras_weights(source_model, target_model, tf)
    logger.info("Mapped %d convolution layers", len(mapping))
    target_model.eval()
    _check_output_parity(
        source_model,
        target_model,
        int(args.f_dim),
        config,
        verification_audio,
        tf,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": target_model.state_dict(),
            "source_checkpoint": str(source_checkpoint),
            "converted_convolution_count": len(mapping),
        },
        output_path,
    )
    logger.info("Saved converted checkpoint to %s", output_path)


def main():
    denoiser_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Convert the original TensorFlow checkpoint to PyTorch."
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        help=(
            "TensorFlow checkpoint prefix (without .index or .data suffix); "
            "defaults to <source-repo>/experiments/trained_model/checkpoint."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=denoiser_root
        / "experiments"
        / "trained_model"
        / "checkpoint.pt",
        help="Destination PyTorch checkpoint file.",
    )
    parser.add_argument(
        "--source-repo",
        type=Path,
        required=True,
        help="Path to the original TensorFlow repository root containing unet.py.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=denoiser_root / "conf" / "conf.yaml",
        help="Configuration used to build both models.",
    )
    parser.add_argument(
        "--verification-audio",
        type=Path,
        help="Audio file used to compare TensorFlow and PyTorch outputs.",
    )
    args = parser.parse_args()
    source_repo = args.source_repo.expanduser().resolve()
    if not (source_repo / "unet.py").is_file():
        parser.error(
            f"--source-repo must point to the original repository root "
            f"containing unet.py: {source_repo}"
        )

    source_checkpoint = (
        args.source_checkpoint.expanduser().resolve()
        if args.source_checkpoint
        else source_repo / "experiments" / "trained_model" / "checkpoint"
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    convert(
        source_checkpoint,
        args.output.expanduser().resolve(),
        source_repo,
        args.config.expanduser().resolve(),
        (
            args.verification_audio.expanduser().resolve()
            if args.verification_audio
            else None
        ),
    )


if __name__ == "__main__":
    main()
