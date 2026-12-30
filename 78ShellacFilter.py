import glob
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
MODERN_CLEAN_DIR = DATA_ROOT / "raw" / "modern_clean"
NOISE_DIR = DATA_ROOT / "intermediate" / "noise_bank"
DEGRADED_DIR = DATA_ROOT / "intermediate" / "modern_degraded_noisy"


def LoadAndApplyRealNoise(noiseFolder, targetLength, targetRate):
    """Selects and concatenates random noise segments from a folder to create a continuous noise signal of the desired length, applying crossfade to avoid abrupt transitions."""

    # Load all WAV files from the specified noise folder
    noiseFiles = glob.glob(os.path.join(noiseFolder, "*.wav"))
    if not noiseFiles:
        raise FileNotFoundError(f"No WAV files found in : {noiseFolder}")

    # Set the crossfade length in samples (50 ms)
    crossfadeLength = int(0.05 * targetRate)
    assembled = np.array([], dtype=np.float32)

    # Keep concatenating random noise segments until the assembled signal reaches the target length
    while len(assembled) < targetLength:
        chosenFile = np.random.choice(noiseFiles)
        noise, sampleRate = sf.read(chosenFile)

        if noise.ndim > 1:
            noise = np.mean(noise, axis=1)

        if sampleRate != targetRate:
            numSamples = int(len(noise) * targetRate / sampleRate)
            noise = signal.resample(noise, numSamples)

        # Data augmentation : invert the noise segment with a 50% probability to increase variability
        if np.random.rand() < 0.5:
            noise = noise[::-1]

        # Normalize the noise segment to have a consistent RMS level
        # (to avoid abrupt changes in volume when concatenating segments)
        segmentRms = np.sqrt(np.mean(noise**2)) + 1e-8
        noise = noise / segmentRms

        # Concatenate the new noise segment to the assembled signal with crossfade
        if len(assembled) == 0:
            assembled = noise
        elif len(assembled) > crossfadeLength and len(noise) > crossfadeLength:
            fadeOut = np.linspace(1.0, 0.0, crossfadeLength)
            fadeIn = np.linspace(0.0, 1.0, crossfadeLength)
            overlap = (
                assembled[-crossfadeLength:] * fadeOut
                + noise[:crossfadeLength] * fadeIn
            )
            assembled = np.concatenate(
                (assembled[:-crossfadeLength], overlap, noise[crossfadeLength:])
            )
        else:
            assembled = np.concatenate((assembled, noise))

    # Trim the assembled noise to the exact target length
    maxStart = len(assembled) - targetLength
    startIndex = np.random.randint(0, maxStart + 1) if maxStart > 0 else 0
    noiseSegment = assembled[startIndex : startIndex + targetLength]

    noiseRms = np.sqrt(np.mean(noiseSegment**2)) + 1e-8
    return noiseSegment / noiseRms


def ApplyWowAndFlutter(audio, sampleRate, wowFrequency=1.3, wowDepth=0.001):
    """WoW and flutter simulation (78 RPM = 1.3 Hz) + shimmer."""
    time = np.arange(len(audio)) / sampleRate
    delaySamples = (
        wowDepth * sampleRate * np.sin(2 * np.pi * wowFrequency * time)
        + (wowDepth * 0.15) * sampleRate * np.sin(2 * np.pi * 12.0 * time)
    )
    indices = np.arange(len(audio)) - delaySamples
    indices = np.clip(indices, 0, len(audio) - 1)
    return np.interp(indices, np.arange(len(audio)), audio)


def ApplyTriodeSaturation(audio, drive=1.8, bias=0.1):
    """Simulate the asymmetric non-linearity of triode tubes (pairs of harmonics)."""
    inputSignal = audio * drive + bias
    outputSignal = np.tanh(inputSignal) - np.tanh(bias)
    inputRms = np.sqrt(np.mean(audio**2)) + 1e-8
    outputRms = np.sqrt(np.mean(outputSignal**2)) + 1e-8
    return outputSignal * (inputRms / outputRms)


def Simulate78T(
    inputWav,
    noiseFolder,
    label="RCA",
    snrDb=20.0,
    targetSampleRate=44100,
    outputWav=None,
):
    """Apply the physical degradations of a 78T to a clean track, then overlay a real surface noise extracted from an archive at the desired SNR.

    Parameters:
        inputWav    : Path to the clean WAV
        noiseFolder : Folder containing real surface noise WAV files
        label        : Label of the 78T (ex: "RCA", "Columbia", "His Master's Voice", etc.) for the egalisation curve
        snrDb       : Desired SNR in dB for the overlay of the real surface noise
        targetSampleRate : Target sample rate for the output WAV (default: 44100 Hz)
    """

    if outputWav is None:
        outputWav = os.path.join(DEGRADED_DIR, os.path.basename(inputWav))
    os.makedirs(os.path.dirname(outputWav), exist_ok=True)
    audio, sampleRate = sf.read(inputWav)

    # Convert to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample to target sample rate
    if targetSampleRate is not None and sampleRate != targetSampleRate:
        numSamples = int(len(audio) * targetSampleRate / sampleRate)
        audio = signal.resample(audio, numSamples)
        sampleRate = targetSampleRate

    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    # Wow and flutter simulation
    audio = ApplyWowAndFlutter(
        audio, sampleRate, wowFrequency=1.3, wowDepth=0.001
    )

    # Saturation triode tube
    audio = ApplyTriodeSaturation(audio, drive=1.8, bias=0.1)

    # Bass loss (high-pass filter) 78T (< 85 Hz)
    highPassSos = signal.butter(8, 85, btype="highpass", fs=sampleRate, output="sos")
    audio = signal.sosfilt(highPassSos, audio)

    # Label egalisation curve (bass cut below turnover frequency)
    turnovers = {"RCA": 500, "Columbia": 300, "HMV": 250}
    turnover = turnovers.get(label, 500)
    bassCutSos = signal.butter(
        2, turnover, btype="highpass", fs=sampleRate, output="sos"
    )
    audio = 0.25 * audio + 0.75 * signal.sosfilt(bassCutSos, audio)

    # 2khz - 4khz notch filter of the old microphone
    notchNumerator, notchDenominator = signal.iirpeak(2800, Q=1.5, fs=sampleRate)
    audio = audio - 0.5 * signal.lfilter(notchNumerator, notchDenominator, audio)

    # Attenuation of zone 3.5khz-7.2khz (low-pass filter) + cutoff at 7.2khz
    severeLowPassSos = signal.butter(
        6, 4000, btype="lowpass", fs=sampleRate, output="sos"
    )
    brickwallLowPassSos = signal.butter(
        10, 7200, btype="lowpass", fs=sampleRate, output="sos"
    )
    audio = 0.85 * signal.sosfilt(
        severeLowPassSos, audio
    ) + 0.15 * signal.sosfilt(brickwallLowPassSos, audio)

    # Overlay real surface noise at the desired SNR
    if noiseFolder:
        realNoise = LoadAndApplyRealNoise(noiseFolder, len(audio), sampleRate)
        signalRms = np.sqrt(np.mean(audio**2)) + 1e-8
        targetNoiseRms = signalRms / (10 ** (snrDb / 20.0))
        audio = audio + realNoise * targetNoiseRms

    # Normalize the final audio to avoid clipping and write to output
    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.89
    sf.write(outputWav, audio, sampleRate, subtype="PCM_24")
    snrInfo = f", SNR={snrDb:.1f} dB" if noiseFolder else ""
    print(f"File ready for the denoiser ({sampleRate} Hz{snrInfo}) : {outputWav}")

if __name__ == "__main__":
    for cleanFile in sorted(MODERN_CLEAN_DIR.rglob("*")):
        if not cleanFile.is_file() or cleanFile.suffix.lower() not in {
            ".wav",
            ".flac",
            ".ogg",
            ".aiff",
            ".aif",
        }:
            continue
        print(f"Processing file: {cleanFile} ...")
        relativePath = cleanFile.relative_to(MODERN_CLEAN_DIR).with_suffix(".wav")
        Simulate78T(
            inputWav=cleanFile,
            noiseFolder=NOISE_DIR,
            label=np.random.choice(["RCA", "Columbia", "HMV"]),
            snrDb=np.random.uniform(16.0, 26.0),
            targetSampleRate=44100,
            outputWav=DEGRADED_DIR / relativePath,
        )