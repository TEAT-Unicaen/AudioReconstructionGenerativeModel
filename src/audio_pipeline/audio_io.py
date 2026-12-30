import math
from pathlib import Path

import numpy as np
from scipy import signal

# Audio file extensions that are considered valid for processing
AUDIO_EXTENSIONS = frozenset(
    {".flac", ".wav", ".aiff", ".aif"}
)

def GetAudioFiles(root, extensions, recursive=True):
    """Recursively or non-recursively find all audio files in the given root directory that match the specified extensions."""
    root = Path(root)
    paths = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path
        for path in paths
        if path.is_file() and path.suffix.lower() in extensions
    )

def ToMono(audio):
    """Convert a multi-channel audio signal to mono by averaging across channels."""
    if audio.ndim > 1:
        return np.mean(audio, axis=1)
    return audio

def ResampleAudio(audio, sourceRate, targetRate):
    """Resample the audio signal from the source sr to the target sr using 'polyphase filtering'."""
    if sourceRate == targetRate:
        return audio
    divisor = math.gcd(sourceRate, targetRate)
    return signal.resample_poly(
        audio,
        targetRate // divisor,
        sourceRate // divisor,
        axis=0,
    )
