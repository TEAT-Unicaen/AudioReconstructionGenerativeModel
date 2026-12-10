"""Run denoiser inference on audio/datasetGenerator/degradedNoisy."""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "datasetGenerator" / "degradedNoisy"
OUTPUT_DIR = PROJECT_ROOT / "datasetOutput"
INFERENCE_SCRIPT = PROJECT_ROOT / "denoiser" / "inference.py"
AUDIO_EXTENSIONS = {".flac", ".wav", ".mp3", ".ogg"}


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--save-noisy-input",
		action="store_true",
		help="Also save noisy inputs in datasetOutput/noisy_input",
	)
	parser.add_argument(
		"--save-residual",
		action="store_true",
		help="Also save residuals in datasetOutput/residual",
	)
	args = parser.parse_args()

	if not INPUT_DIR.is_dir():
		print(f"Input folder not found: {INPUT_DIR}", file=sys.stderr)
		return 1

	audio_files = sorted(
		path for path in INPUT_DIR.iterdir()
		if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
	)
	if not audio_files:
		print(f"No audio files found in: {INPUT_DIR}", file=sys.stderr)
		return 1

	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	for audio_file in audio_files:
		command = [
			sys.executable,
			str(INFERENCE_SCRIPT),
			f'inference.audio="{audio_file.as_posix()}"',
			f'inference.output_dir="{OUTPUT_DIR.as_posix()}"',
			f"inference.save_noisy_input={str(args.save_noisy_input).lower()}",
			f"inference.save_residual={str(args.save_residual).lower()}",
		]
		print(f"Processing {audio_file.name}", flush=True)
		try:
			subprocess.run(command, cwd=INFERENCE_SCRIPT.parent, check=True)
		except (OSError, subprocess.CalledProcessError) as error:
			print(f"Pipeline failed on {audio_file.name}: {error}", file=sys.stderr)
			return 1
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
