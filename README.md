# 78 RPM Shellac Historical Audio Restoration & Bandwidth Extension Pipeline

This repository contains the data preprocessing, synthetic degradation, and noise extraction pipeline for restoring 1930s 78 RPM shellac records. The end goal of the project is to reconstruct missing frequency bands, specifically **sub-bass (< 80 Hz)**, **severely attenuated upper-mids (3.5 kHz – 7.2 kHz)**, and **dead high frequencies (> 7.2 kHz up to 24 kHz)** using a semi-supervised deep learning architecture.

---

## 1. Pipeline Overview & Methodology

Because paired clean/degraded historical recordings do not exist in sufficient quantities, we rely on a **synthetic-to-real data generation strategy**:

1. **Physical 78 RPM Simulation (`78SchellacFilter.py`)**: Applies historical acoustic/electrical recording degradations (wow & flutter, triode saturation, pre-RIAA turnover EQ, microphone notch, and high-frequency roll-off) to modern uncompressed tracks (*MUSDB18-HQ*), then overlays the extracted real surface noise at a controlled Signal-to-Noise Ratio (SNR).
2. **Pre-Denoising (`denoising-historical-recordings` converted to Pytorch)**: Passes both the synthetically degraded tracks and real 78 RPM archives through the same PyTorch U-Net denoiser. This eliminates the domain gap by ensuring the downstream Bandwidth Extension (BWE) model always receives consistent post-denoiser spectral artifacts and residual noise floors.
3. TODO

---

## 2. Dataset generation

Place clean modern tracks in `data\raw\modern_clean`, real 78 rpm recordings in
`data\raw\real_78rpm`, and isolated surface-noise excerpts in
`data\intermediate\noise_bank`. The 78 rpm simulation reads the first and third
folders and writes its outputs to `data\intermediate\modern_degraded_noisy`.
The denoiser's separate training corpus remains under `denoiser\dataset`.

```powershell
python 78ShellacFilter.py
```

Prepare the semi-supervised dataset by running denoiser inference on the
synthetic degraded tracks and real recordings:

```powershell
python DatasetPipeline.py
```

The resulting tree is `data\ready_for_training`: denoised synthetic tracks and
their matching clean targets are stored in `paired_train` or `paired_val`, and
denoised real recordings are stored in `unpaired_real\X_real`. The validation
split is deterministic, uses complete tracks (not chunks), and defaults to
15 percent. The exact percentage is constrained by the number of whole tracks.
Clean targets are converted to the denoiser output sample rate and exact frame
count.

---

## 3. Environment Setup & Denoiser Training

### Prerequisites
* Python 3.9+
* PyTorch (with CUDA support recommended)
* Audio libraries: `numpy`, `scipy`, `soundfile`, `tqdm`

Install the dependencies :

```powershell
pip install -r requirements.txt
```

Download the dataset for the denoiser :

```powershell
TODO
```

To train the PyTorch model:

```powershell
python train.py
```

Training writes `checkpoint.pt` and `best_checkpoint.pt` to `experiments\trained_model\`. Run inference with `python inference.py inference.audio="C:\path\to\audio.wav"`.

## 4. Utils

### Dataset CSV generation

Generate or refresh the noise metadata CSV required by the denoiser dataset
loader. The script scans `denoiser\dataset\noise`, groups audio segments by
recording, chooses the longest segment, and assigns deterministic
train/validation/test splits. During training, noise files with a different
sample rate are resampled to the configured rate.

```powershell
python utils\GenerateDatasetCsv.py
```

### OperaRecordingDownloader

The downloader uses the `internetarchive` Python library to search Archive.org
for every entry in `utils\clean_music_metadata.csv`. It saves recordings with
a matching audio file as 44.1 kHz WAV files under
`denoiser\dataset\music`; MP3 files are decoded with `miniaudio`. The CSV's
`split` column is used as-is (`train`, `validation`, or `test`). No license
filtering is performed; entries without a matching audio file are reported.
Existing audio files are kept and never overwritten. A progress bar shows the
current recording. Network requests have timeouts, and failed recordings are
reported after the rest have been processed.

```powershell
python utils\OperaRecordingDownloader.py
```
