import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_pipeline.audio_io import AUDIO_EXTENSIONS, GetAudioFiles
from audio_pipeline.dataset_pipeline import AssignValidationTracks, WriteAlignedTarget


class DatasetPipelineTests(unittest.TestCase):
    def test_AudioFileDiscoveryUsesConfiguredExtensions(self):
        with tempfile.TemporaryDirectory() as tempDirectory:
            root = Path(tempDirectory)
            expectedExtensions = {
                ".flac",
                ".wav",
                ".aiff",
                ".aif",
            }
            for extension in expectedExtensions:
                (root / f"track{extension}").touch()
            for name in ("notes.txt", "track.mp3"):
                (root / name).touch()

            audioFiles = GetAudioFiles(root, AUDIO_EXTENSIONS)

            self.assertEqual(
                {path.suffix for path in audioFiles},
                expectedExtensions,
            )

    def test_ValidationSplitIsDeterministicAndTrackLevel(self):
        root = Path("synthetic")
        tracks = [root / f"track_{index}.wav" for index in range(100)]

        first = AssignValidationTracks(tracks, root, 0.15)
        second = AssignValidationTracks(tracks, root, 0.15)

        self.assertEqual(first, second)
        self.assertEqual(sum(split == "validation" for split in first.values()), 15)
        self.assertEqual(set(first), set(tracks))

    def test_CleanTargetMatchesDenoisedRateAndFrameCount(self):
        with tempfile.TemporaryDirectory() as temporaryDir:
            root = Path(temporaryDir)
            cleanPath = root / "clean.wav"
            denoisedPath = root / "denoised.wav"
            targetPath = root / "target.wav"
            clean = np.zeros((48000, 2), dtype=np.float32)
            sf.write(cleanPath, clean, 48000)
            sf.write(denoisedPath, np.zeros(44100), 44100)

            WriteAlignedTarget(cleanPath, denoisedPath, targetPath)

            targetInfo = sf.info(targetPath)
            self.assertEqual(targetInfo.samplerate, 44100)
            self.assertEqual(targetInfo.frames, 44100)
            self.assertEqual(targetInfo.channels, 1)


if __name__ == "__main__":
    unittest.main()
