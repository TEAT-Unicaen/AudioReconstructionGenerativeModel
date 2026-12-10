import ast
import glob
import os
import random
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from torch.utils.data import IterableDataset, TensorDataset, get_worker_info
from tqdm import tqdm


def _extend_sample(data, sample_rate, target_length):
    if len(data) >= target_length:
        return data[:target_length]

    window_length = 44100
    overlap = window_length // 2
    window = np.hanning(window_length)
    period = int(60 / 78 * sample_rate)
    complete_periods = len(data) // period
    if len(data) % period <= overlap:
        complete_periods -= 1
    complete_periods *= period
    if complete_periods <= 0:
        raise ValueError("Noise sample is too short to extend safely.")

    left = data[:overlap] * window[:overlap, None]
    right = (
        data[complete_periods : complete_periods + overlap]
        * window[overlap:, None]
    )
    initial = np.concatenate((data[:complete_periods], right))
    repeated = np.concatenate((left, data[overlap:complete_periods], right))
    final = np.concatenate((left, data[overlap:]))

    output = np.zeros((target_length, 2))
    initial_end = complete_periods + overlap
    output[:initial_end] = initial
    pointer = complete_periods
    while target_length > pointer + initial_end:
        output[pointer : pointer + initial_end] += repeated
        pointer += complete_periods
    output[pointer:] += final[: target_length - pointer]
    return output


def _noise_sample_generator(info_file, sample_rate, target_length, split):
    noise_root = os.path.dirname(info_file)
    records = pd.read_csv(info_file)
    records = records[records["split"] == split].reset_index(drop=True)
    if records.empty:
        raise ValueError(f"No noise recordings found for split '{split}' in {info_file}")

    while True:
        indices = list(range(len(records)))
        random.shuffle(indices)
        for index in indices:
            row = records.iloc[index]
            segments = ast.literal_eval(row["segments"])
            segment = segments[np.random.randint(len(segments))]
            file_path = os.path.join(noise_root, row["recording"], segment)
            data, source_rate = sf.read(file_path)

            if source_rate != sample_rate:
                divisor = gcd(source_rate, sample_rate)
                data = signal.resample_poly(
                    data,
                    sample_rate // divisor,
                    source_rate // divisor,
                    axis=0,
                )

            yield _extend_sample(data, sample_rate, target_length)


def generate_val_data(path_music, path_noises, fs, seg_len_s):
    segment_length = int(fs * seg_len_s)
    clean_files = [
        file_path
        for music_path in path_music
        for file_path in glob.glob(os.path.join(music_path, "*.wav"))
    ]
    if not clean_files:
        raise ValueError("No validation audio files were found.")

    clean_segments = []
    for file_path in tqdm(clean_files, desc="Loading validation audio"):
        data, sample_rate = sf.read(file_path)
        if sample_rate != fs:
            raise ValueError(f"{file_path} has sample rate {sample_rate}; expected {fs}.")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = data / np.max(np.abs(data))
        segment_count = len(data) // segment_length
        clean_segments.extend(
            data[index * segment_length : (index + 1) * segment_length].astype(np.float32)
            for index in range(segment_count)
        )

    snr_db_values = np.random.uniform(2, 20, len(clean_segments))
    scale_db_values = np.random.uniform(-6, 4, len(clean_segments))
    noise_generator = _noise_sample_generator(
        os.path.join(path_noises, "info.csv"),
        fs,
        segment_length,
        "validation",
    )

    noisy_segments = []
    scaled_clean_segments = []
    for clean, snr_db, scale_db in tqdm(
        zip(clean_segments, snr_db_values, scale_db_values),
        total=len(clean_segments),
        desc="Preparing validation data",
    ):
        noise = next(noise_generator)
        if noise.ndim > 1:
            noise = np.mean(noise, axis=1)
        noise = noise / np.max(np.abs(noise))

        snr = 10 ** (snr_db / 10)
        scale = 10 ** (scale_db / 10)
        clean_power = np.var(clean)
        noise_power = np.var(noise)
        noisy = clean + np.sqrt(clean_power / (snr * noise_power)) * noise

        noisy_segments.append((noisy * scale).astype(np.float32))
        scaled_clean_segments.append((clean * scale).astype(np.float32))

    return noisy_segments, scaled_clean_segments


def generate_train_data(path_music, path_noises, fs=44100, seg_len_s=5):
    segment_length = int(fs * seg_len_s)
    train_files = [
        file_path
        for music_path in path_music
        for file_path in glob.glob(os.path.join(music_path, "*.wav"))
    ]
    if not train_files:
        raise ValueError("No training audio files were found.")

    worker = get_worker_info()
    if worker is not None:
        train_files = train_files[worker.id :: worker.num_workers]

    noise_generator = _noise_sample_generator(
        os.path.join(path_noises, "info.csv"),
        fs,
        segment_length,
        "train",
    )

    while True:
        random.shuffle(train_files)
        for file_path in train_files:
            clean, sample_rate = sf.read(file_path)
            if sample_rate != fs:
                raise ValueError(f"{file_path} has sample rate {sample_rate}; expected {fs}.")
            if clean.ndim > 1:
                clean = np.mean(clean, axis=1)
            clean = clean / np.max(np.abs(clean))

            segment_count = len(clean) // segment_length
            if segment_count == 0:
                clean = np.concatenate(
                    (clean, np.zeros(2 * segment_length - len(clean)))
                )
                clean = np.roll(clean, np.random.randint(0, segment_length))
            pointer = (
                np.random.randint(0, segment_length)
                if segment_count > 1
                else 0
            )

            while True:
                clean_segment = clean[pointer : pointer + segment_length].astype(
                    np.float32
                )
                noise = next(noise_generator)
                if noise.ndim > 1:
                    noise = np.mean(noise, axis=1)
                noise = noise / np.max(np.abs(noise))

                snr_db = np.random.uniform(2, 20)
                scale_db = np.random.uniform(-6, 4)
                snr = 10 ** (snr_db / 10)
                scale = 10 ** (scale_db / 10)
                clean_power = np.var(clean_segment)
                noise_power = np.var(noise)
                noisy_segment = clean_segment + np.sqrt(
                    clean_power / (snr * noise_power)
                ) * noise

                yield (
                    (noisy_segment * scale).astype(np.float32),
                    (clean_segment * scale).astype(np.float32),
                )

                pointer += segment_length
                if pointer + segment_length > len(clean):
                    break


class _TrainingDataset(IterableDataset):
    def __init__(self, path_music, path_noises, fs, seg_len_s, buffer_size):
        self.path_music = path_music
        self.path_noises = path_noises
        self.fs = fs
        self.seg_len_s = seg_len_s
        self.buffer_size = buffer_size

    def __iter__(self):
        samples = generate_train_data(
            self.path_music,
            self.path_noises,
            self.fs,
            self.seg_len_s,
        )
        buffer = []
        for sample in samples:
            if len(buffer) < self.buffer_size:
                buffer.append(sample)
                continue
            index = np.random.randint(len(buffer))
            yield buffer[index]
            buffer[index] = sample


def _tensor_dataset(noisy, clean):
    noisy_tensor = torch.from_numpy(np.asarray(noisy, dtype=np.float32))
    clean_tensor = torch.from_numpy(np.asarray(clean, dtype=np.float32))
    return TensorDataset(noisy_tensor, clean_tensor)


def load_data(
    buffer_size,
    path_train,
    path_val,
    path_noise,
    fs=44100,
    seg_len_s=5,
):
    print("Loading validation data...")
    noisy_val, clean_val = generate_val_data(path_val, path_noise, fs, seg_len_s)

    train_dataset = _TrainingDataset(
        path_train,
        path_noise,
        fs,
        seg_len_s,
        buffer_size,
    )

    print("Validation data loaded.")
    return train_dataset, _tensor_dataset(noisy_val, clean_val)
