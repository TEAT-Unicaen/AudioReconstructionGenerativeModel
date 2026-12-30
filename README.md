# 78 RPM Shellac Historical Audio Restoration & Bandwidth Extension Pipeline

This repository contains the data preprocessing, synthetic degradation, and noise extraction pipeline for restoring 1930s 78 RPM shellac records. The end goal of the project is to reconstruct missing frequency bands, specifically **sub-bass (< 80 Hz)**, **severely attenuated upper-mids (3.5 kHz – 7.2 kHz)**, and **dead high frequencies (> 7.2 kHz up to 24 kHz)** using a semi-supervised deep learning architecture.

---

## 1. Pipeline Overview & Methodology

Because paired clean/degraded historical recordings do not exist in sufficient quantities because nobody was recording a second version of the audio with a SHURE SM7B in 1930, we rely on a **synthetic-to-real data generation strategy**:

1. **Physical 78 RPM simulation (`audio_pipeline.shellac_filter`)**: Applies historical recording degradations to clean modern tracks and overlays real surface noise.
2. **Denoiser inference**: Processes synthetic and real recordings with the provided PyTorch checkpoint; the denoiser is not retrained in this project.
3. **Semi-supervised dataset preparation**: Creates aligned synthetic pairs and denoised unpaired real recordings for the downstream restoration model.

---

## 2. Dataset generation

Place clean modern tracks in `data\raw\modern_clean`, real 78 rpm recordings in
`data\raw\real_78rpm`, and isolated surface-noise excerpts in
`data\intermediate\noise_bank`. The 78 rpm simulation reads the first and third
folders and writes its outputs to `data\intermediate\modern_degraded_noisy`.
The pretrained denoiser checkpoint is kept at
`denoiser\experiments\trained_model\checkpoint.pt`.

Install the package and its runtime dependencies. From inside `audio/`:

```powershell
python -m pip install -r requirements.txt
```

If your terminal is in the parent folder that contains `audio/`, install it
using the project path instead:

```powershell
python -m pip install -e .\audio
```

```powershell
python -m audio_pipeline.shellac_filter
```

Prepare the semi-supervised dataset by running denoiser inference on the
synthetic degraded tracks and real recordings:

```powershell
python -m audio_pipeline.dataset_pipeline
```

The resulting tree is `data\ready_for_training`: denoised synthetic tracks and
their matching clean targets are stored in `paired_train` or `paired_val`, and
denoised real recordings are stored in `unpaired_real\X_real`. The validation
split is deterministic, uses complete tracks (not chunks), and defaults to
15 percent. The exact percentage is constrained by the number of whole tracks.
Clean targets are converted to the denoiser output sample rate and exact frame
count.

CSV manifests are generated automatically at the end of dataset preparation.
To regenerate them without rerunning denoiser inference:

```powershell
python -m audio_pipeline.generate_dataset_csv
```

The manifests are written to `data\ready_for_training`. `train_paired` and
`val_paired` contain paths relative to that directory, with columns
`chemin_X_synth`, `chemin_Y_target`, and `label_78t`; `label_78t` is `1` for
these simulated 78 rpm tracks. `train_unpaired` contains the relative
`chemin_X_real` paths. The generator rejects missing paired counterparts and
any track shared between the paired train and validation splits.

---

## 3. Denoiser inference

### Prerequisites
* Python 3.9+
* PyTorch
* `numpy`, `scipy`, `soundfile`, `hydra-core`, `tqdm`

The installation above includes the inference dependencies.

The inference script load the existing checkpoint and does not train or update
weights. Run inference on one file with:

```powershell
python denoiser\inference.py inference.audio="C:\path\to\audio.wav"
```

The TensorFlow-to-PyTorch conversion is optional and only needed if the
pretrained `checkpoint.pt` must be rebuilt from the original TensorFlow
checkpoint. It needs the original `denoising-historical-recordings` repository
and TensorFlow, so we advise to use a separate environment:

```powershell
python -m venv .venv-convert
.\.venv-convert\Scripts\Activate.ps1
pip install -r requirements-convert.txt
python denoiser\convert_tf_checkpoint.py --source-repo "C:\path\to\denoising-historical-recordings"
```

`--source-repo` is required and must point to the root of the original
TensorFlow repository. The checkpoint prefix defaults to
`<source-repo>\experiments\trained_model\checkpoint`; use `--source-checkpoint`
to select another one.
