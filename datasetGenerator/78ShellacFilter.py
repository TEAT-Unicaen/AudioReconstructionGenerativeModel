import glob
import os
import numpy as np
import soundfile as sf
from scipy import signal


def LoadAndApplyRealNoise(noise_folder, target_length, target_sr):
    """Selectionne a noise file and paste it over the audio, by adapting it to the target sample rate and extracting a segment of length `target_length`."""
    noise_files = glob.glob(os.path.join(noise_folder, "*.wav"))
    if not noise_files:
        raise FileNotFoundError(
            f"No WAV files found in : {noise_folder}"
        )

    chosen_file = np.random.choice(noise_files)
    noise, sr = sf.read(chosen_file)

    # Convert to mono if necessary
    if noise.ndim > 1:
        noise = np.mean(noise, axis=1)

    # Resample to target sample rate
    if sr != target_sr:
        num_samples = int(len(noise) * target_sr / sr)
        noise = signal.resample(noise, num_samples)

    # Ensure the noise is at least as long as the target length
    if len(noise) < target_length:
        repeats = int(np.ceil(target_length / len(noise)))
        noise = np.tile(noise, repeats)

    # Extract a random segment of the desired length
    max_start = len(noise) - target_length
    start_idx = np.random.randint(0, max_start + 1) if max_start > 0 else 0
    noise_segment = noise[start_idx : start_idx + target_length]

    # Normalize the noise segment to have unit RMS
    noise_rms = np.sqrt(np.mean(noise_segment**2)) + 1e-8
    return noise_segment / noise_rms


def ApplyWowAndFlutter(audio, sr, wow_freq=1.3, wow_depth=0.001):
    """WoW and flutter simulation (78 RPM = 1.3 Hz) + shimmer."""
    t = np.arange(len(audio)) / sr
    delay_samples = (
        wow_depth * sr * np.sin(2 * np.pi * wow_freq * t)
        + (wow_depth * 0.15) * sr * np.sin(2 * np.pi * 12.0 * t)
    )
    indices = np.arange(len(audio)) - delay_samples
    indices = np.clip(indices, 0, len(audio) - 1)
    return np.interp(indices, np.arange(len(audio)), audio)


def ApplyTriodeSaturation(audio, drive=1.8, bias=0.1):
    """Simulate the asymmetric non-linearity of triode tubes (pairs of harmonics)."""
    x = audio * drive + bias
    y = np.tanh(x) - np.tanh(bias)
    rms_in = np.sqrt(np.mean(audio**2)) + 1e-8
    rms_out = np.sqrt(np.mean(y**2)) + 1e-8
    return y * (rms_in / rms_out)


def Simulate78T(
    input_wav,
    noise_folder,
    label="RCA",
    snr_db=20.0,
    target_sr=44100,
):
    """Apply the physical degradations of a 78T to a clean track, then overlay a real surface noise extracted from an archive at the desired SNR.

    Parameters:
        input_wav    : Path to the clean WAV
        noise_folder : Folder containing real surface noise WAV files
        label        : Label of the 78T (ex: "RCA", "Columbia", "His Master's Voice", etc.) for the egalisation curve
        snr_db       : Desired SNR in dB for the overlay of the real surface noise
        target_sr    : Target sample rate for the output WAV (default: 44100 Hz)
    """

    output_dir = os.path.join(os.path.dirname(__file__), "degradedNoisy")
    os.makedirs(output_dir, exist_ok=True)
    output_wav = os.path.join(output_dir, os.path.basename(input_wav))
    audio, sr = sf.read(input_wav)

    # Convert to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample to target sample rate
    if target_sr is not None and sr != target_sr:
        num_samples = int(len(audio) * target_sr / sr)
        audio = signal.resample(audio, num_samples)
        sr = target_sr

    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    # Wow and flutter simulation
    audio = ApplyWowAndFlutter(audio, sr, wow_freq=1.3, wow_depth=0.001)

    # Saturation triode tube
    audio = ApplyTriodeSaturation(audio, drive=1.8, bias=0.1)

    # Bass loss (high-pass filter) 78T (< 85 Hz)
    sos_hp = signal.butter(8, 85, btype="highpass", fs=sr, output="sos")
    audio = signal.sosfilt(sos_hp, audio)

    # Label egalisation curve (bass cut below turnover frequency)
    turnovers = {"RCA": 500, "Columbia": 300, "HMV": 250}
    turnover = turnovers.get(label, 500)
    sos_bass_cut = signal.butter(
        2, turnover, btype="highpass", fs=sr, output="sos"
    )
    audio = 0.25 * audio + 0.75 * signal.sosfilt(sos_bass_cut, audio)

    # 2khz - 4khz notch filter of the old microphone
    b_n, a_n = signal.iirpeak(2800, Q=1.5, fs=sr)
    audio = audio - 0.5 * signal.lfilter(b_n, a_n, audio)

    # Attenuation of zone 3.5khz-7.2khz (low-pass filter) + cutoff at 7.2khz
    sos_lp_severe = signal.butter(
        6, 4000, btype="lowpass", fs=sr, output="sos"
    )
    sos_lp_brickwall = signal.butter(
        10, 7200, btype="lowpass", fs=sr, output="sos"
    )
    audio = 0.85 * signal.sosfilt(
        sos_lp_severe, audio
    ) + 0.15 * signal.sosfilt(sos_lp_brickwall, audio)

    # Overlay real surface noise at the desired SNR
    if noise_folder:
        real_noise = LoadAndApplyRealNoise(noise_folder, len(audio), sr)
        signal_rms = np.sqrt(np.mean(audio**2)) + 1e-8
        target_noise_rms = signal_rms / (10 ** (snr_db / 20.0))
        audio = audio + real_noise * target_noise_rms

    # Normalize the final audio to avoid clipping and write to output
    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.89
    sf.write(output_wav, audio, sr, subtype="PCM_24")
    snr_info = f", SNR={snr_db:.1f} dB" if noise_folder else ""
    print(f"File ready for the denoiser ({sr} Hz{snr_info}) : {output_wav}")


Simulate78T(
    input_wav="DonquixoteDoflamingo.wav",
    noise_folder="/noiseSnippets",
    label=np.random.choice(["RCA", "Columbia", "HMV"]),
    snr_db=np.random.uniform(16.0, 26.0),
    target_sr=44100
)