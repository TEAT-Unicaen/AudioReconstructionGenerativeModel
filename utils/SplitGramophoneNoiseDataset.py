from pathlib import Path
import random
import shutil

TRAIN_RATIO = 0.8  # Ratio of files to be used for training

def main():
	dataset_dir = Path(__file__).resolve().parent
	train_dir = dataset_dir / "train"
	test_dir = dataset_dir / "test"
	output_dirs = {train_dir.resolve(), test_dir.resolve()}

	wav_files = sorted(
		path
		for path in dataset_dir.rglob("*")
		if path.is_file()
		and path.suffix.lower() == ".wav"
		and not any(parent.resolve() in output_dirs for parent in path.parents)
	)

	# Flatten files while avoiding collisions from identical names in subfolders.
	used_names = set()
	flattened_files = []
	for source in wav_files:
		name = source.name
		stem = source.stem
		suffix = source.suffix
		counter = 2
		while name.casefold() in used_names:
			name = f"{stem}_{counter}{suffix}"
			counter += 1
		used_names.add(name.casefold())
		flattened_files.append((source, name))

	random.Random(42).shuffle(flattened_files)
	split_index = int(len(flattened_files) * TRAIN_RATIO)
	for output_dir in (train_dir, test_dir):
		if output_dir.exists():
			shutil.rmtree(output_dir)

	for destination, files in (
		(train_dir, flattened_files[:split_index]),
		(test_dir, flattened_files[split_index:]),
	):
		destination.mkdir(parents=True, exist_ok=True)
		for source, name in files:
			target = destination / name
			shutil.copy2(source, target)

	print(
		f"Split {len(flattened_files)} WAV files: {split_index} train, "
		f"{len(flattened_files) - split_index} test."
	)


if __name__ == "__main__":
	main()
