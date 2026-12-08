import torch
import torch.nn.functional as F


def stft_audio(audio, win_size, hop_size, pad_end=False):
    if audio.ndim != 2:
        raise ValueError("Expected audio with shape [batch, samples]")
    if pad_end:
        frame_count = (audio.shape[-1] + hop_size - 1) // hop_size
        required_size = (frame_count - 1) * hop_size + win_size
        audio = F.pad(audio, (0, max(0, required_size - audio.shape[-1])))
    window = torch.hamming_window(
        win_size, periodic=True, device=audio.device, dtype=audio.dtype
    )
    spectrum = torch.stft(
        audio,
        n_fft=win_size,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        return_complex=True,
    )
    return torch.view_as_real(spectrum).permute(0, 3, 2, 1).contiguous()


def istft_audio(spectrogram, win_size, hop_size, length):
    if spectrogram.ndim != 4 or spectrogram.shape[1] != 2:
        raise ValueError(
            "Expected spectrogram with shape [batch, 2, time, frequency]"
        )
    complex_spectrum = torch.view_as_complex(
        spectrogram.permute(0, 3, 2, 1).contiguous()
    )
    window = torch.hamming_window(
        win_size,
        periodic=True,
        device=spectrogram.device,
        dtype=spectrogram.dtype,
    )
    return torch.istft(
        complex_spectrum,
        n_fft=win_size,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        length=length,
    )
