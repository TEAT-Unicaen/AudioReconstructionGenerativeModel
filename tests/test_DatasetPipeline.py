import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audio_pipeline.audio_io import AUDIO_EXTENSIONS, GetAudioFiles
from audio_pipeline.dataset_pipeline import (
    READY_DIR,
    AssignValidationTracks,
    WriteAlignedTarget,
    main,
)
from audio_pipeline.generate_dataset_csv import GenerateManifests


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

    def test_ManifestGenerationWritesRelativeCsvAndKeepsSplitsDisjoint(self):
        with tempfile.TemporaryDirectory() as temporaryDir:
            readyDir = Path(temporaryDir)
            for split, track in (("train", "train_song"), ("val", "validation_song")):
                synthPath = readyDir / f"paired_{split}" / "X_synth" / f"{track}.wav"
                targetPath = readyDir / f"paired_{split}" / "Y_target" / f"{track}.wav"
                synthPath.parent.mkdir(parents=True)
                targetPath.parent.mkdir(parents=True)
                synthPath.touch()
                targetPath.touch()

            realPath = readyDir / "unpaired_real" / "X_real" / "real_song.wav"
            realPath.parent.mkdir(parents=True)
            realPath.touch()

            GenerateManifests(readyDir)

            with (readyDir / "train_paired.csv").open(
                newline="", encoding="utf-8"
            ) as csv_file:
                train_rows = list(csv.DictReader(csv_file))
            self.assertEqual(
                train_rows,
                [
                    {
                        "chemin_X_synth": "paired_train/X_synth/train_song.wav",
                        "chemin_Y_target": "paired_train/Y_target/train_song.wav",
                        "label_78t": "1",
                    }
                ],
            )
            with (readyDir / "val_paired.csv").open(
                newline="", encoding="utf-8"
            ) as csv_file:
                validation_rows = list(csv.DictReader(csv_file))
            self.assertEqual(
                validation_rows[0]["chemin_X_synth"],
                "paired_val/X_synth/validation_song.wav",
            )
            with (readyDir / "train_unpaired.csv").open(
                newline="", encoding="utf-8"
            ) as csv_file:
                unpaired_rows = list(csv.DictReader(csv_file))
            self.assertEqual(
                unpaired_rows,
                [{"chemin_X_real": "unpaired_real/X_real/real_song.wav"}],
            )
            self.assertFalse((readyDir / "train_paired.json").exists())

    def test_ManifestGenerationRejectsOverlappingPairedTracks(self):
        with tempfile.TemporaryDirectory() as temporaryDir:
            readyDir = Path(temporaryDir)
            for split in ("train", "val"):
                for folder in ("X_synth", "Y_target"):
                    trackPath = readyDir / f"paired_{split}" / folder / "same_song.wav"
                    trackPath.parent.mkdir(parents=True)
                    trackPath.touch()
            realDir = readyDir / "unpaired_real" / "X_real"
            realDir.mkdir(parents=True)

            with self.assertRaisesRegex(ValueError, "same tracks"):
                GenerateManifests(readyDir)

    def test_PipelineGeneratesManifestsAfterPreparingBothDatasets(self):
        events = []
        with patch(
            "audio_pipeline.dataset_pipeline.PrepareSynthetic",
            side_effect=lambda fraction: events.append(("synthetic", fraction)),
        ):
            with patch(
                "audio_pipeline.dataset_pipeline.PrepareReal",
                side_effect=lambda: events.append(("real",)),
            ):
                with patch(
                    "audio_pipeline.dataset_pipeline.GenerateManifests",
                    side_effect=lambda readyDir: events.append(
                        ("manifests", readyDir)
                    ),
                ):
                    self.assertEqual(main([]), 0)

        self.assertEqual(
            events,
            [
                ("synthetic", 0.15),
                ("real",),
                ("manifests", READY_DIR),
            ],
        )


if __name__ == "__main__":
    unittest.main()
