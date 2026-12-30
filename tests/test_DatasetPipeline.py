import tempfile
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DatasetPipeline import _validation_tracks, _write_aligned_target


class DatasetPipelineTests(unittest.TestCase):
    def test_validation_split_is_deterministic_and_track_level(self):
        root = Path("synthetic")
        tracks = [root / f"track_{index}.wav" for index in range(100)]

        first = _validation_tracks(tracks, root, 0.15)
        second = _validation_tracks(tracks, root, 0.15)

        self.assertEqual(first, second)
        self.assertEqual(sum(split == "validation" for split in first.values()), 15)
        self.assertEqual(set(first), set(tracks))

    def test_clean_target_matches_denoised_rate_and_frame_count(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            clean_path = root / "clean.wav"
            denoised_path = root / "denoised.wav"
            target_path = root / "target.wav"
            clean = np.zeros((48000, 2), dtype=np.float32)
            sf.write(clean_path, clean, 48000)
            sf.write(denoised_path, np.zeros(44100), 44100)

            _write_aligned_target(clean_path, denoised_path, target_path)

            target_info = sf.info(target_path)
            self.assertEqual(target_info.samplerate, 44100)
            self.assertEqual(target_info.frames, 44100)
            self.assertEqual(target_info.channels, 1)


if __name__ == "__main__":
    unittest.main()
