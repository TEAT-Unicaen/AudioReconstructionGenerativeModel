import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERTER_SCRIPT = PROJECT_ROOT / "denoiser" / "convert_tf_checkpoint.py"


class ConvertCheckpointCliTests(unittest.TestCase):
    def RunConverter(self, *arguments):
        return subprocess.run(
            [sys.executable, str(CONVERTER_SCRIPT), *map(str, arguments)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_SourceRepositoryArgumentIsRequired(self):
        result = self.RunConverter()

        self.assertEqual(result.returncode, 2)
        self.assertIn("--source-repo", result.stderr)
        self.assertIn("required", result.stderr)

    def test_SourceRepositoryMustContainOriginalModel(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            result = self.RunConverter("--source-repo", temporaryDirectory)

        self.assertEqual(result.returncode, 2)
        self.assertIn("must point to the original repository root", result.stderr)


if __name__ == "__main__":
    unittest.main()