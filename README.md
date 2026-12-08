# 78 RPM Shellac Historical Audio Restoration & Bandwidth Extension Pipeline

This repository contains the data preprocessing, synthetic degradation, and noise extraction pipeline for restoring 1930s 78 RPM shellac records. The end goal of the project is to reconstruct missing frequency bands—specifically **sub-bass (< 80 Hz)**, **severely attenuated upper-mids (3.5 kHz – 7.2 kHz)**, and **dead high frequencies (> 7.2 kHz up to 24 kHz)**—using a semi-supervised deep learning architecture.

---

## 1. Pipeline Overview & Methodology

Because paired clean/degraded historical recordings do not exist in sufficient quantities, we rely on a **synthetic-to-real data generation strategy**:

1. **Physical 78 RPM Simulation (`78SchellacFilter.py`)**: Applies historical acoustic/electrical recording degradations (wow & flutter, triode saturation, pre-RIAA turnover EQ, microphone notch, and high-frequency roll-off) to modern uncompressed tracks (*MUSDB18-HQ*), then overlays the extracted real surface noise at a controlled Signal-to-Noise Ratio (SNR).
2. **Pre-Denoising (`denoising-historical-recordings`)**: Passes both the synthetically degraded tracks and real 78 RPM archives through the same PyTorch U-Net denoiser. This eliminates the domain gap by ensuring the downstream Bandwidth Extension (BWE) model always receives consistent post-denoiser spectral artifacts and residual noise floors.
3. TODO

---

## 2. Environment Setup & Denoiser Training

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
#TODO
```

To train the PyTorch model:

```powershell
python train.py
```

Training writes `checkpoint.pt` and `best_checkpoint.pt` to `experiments\trained_model\`. Run inference with `python inference.py inference.audio="C:\path\to\audio.wav"`.

