# 78 RPM Shellac Historical Audio Restoration & Bandwidth Extension Pipeline

This repository contains the data preprocessing, synthetic degradation, and noise extraction pipeline for restoring 1930s 78 RPM shellac records. The end goal of the project is to reconstruct missing frequency bands—specifically **sub-bass (< 80 Hz)**, **severely attenuated upper-mids (3.5 kHz – 7.2 kHz)**, and **dead high frequencies (> 7.2 kHz up to 24 kHz)**—using a semi-supervised deep learning architecture.

---

## 1. Pipeline Overview & Methodology

Because paired clean/degraded historical recordings do not exist in sufficient quantities, we rely on a **synthetic-to-real data generation strategy**:

1. **Real Noise Extraction (`78NoiseExtractor.py`)**: Uses a pre-trained 78 RPM denoiser (`denoising-historical-recordings`) on real historical archives (*The Great 78 Project*) to isolate pure residual surface noise, clicks, and mains hum from silent run-in/run-out grooves.
2. **Physical 78 RPM Simulation (`78SchellacFilter.py`)**: Applies historical acoustic/electrical recording degradations (wow & flutter, triode saturation, pre-RIAA turnover EQ, microphone notch, and high-frequency roll-off) to modern uncompressed tracks (*MUSDB18-HQ*), then overlays the extracted real surface noise at a controlled Signal-to-Noise Ratio (SNR).
3. **Pre-Denoising (`denoising-historical-recordings`)**: Passes both the synthetically degraded tracks and real 78 RPM archives through the exact same pre-trained U-Net denoiser. This eliminates the domain gap by ensuring the downstream Bandwidth Extension (BWE) model always receives consistent post-denoiser spectral artifacts and residual noise floors.

---

## 2. Environment Setup & Pre-trained Denoiser Installation

### Prerequisites
* Python 3.9+
* PyTorch (with CUDA support recommended)
* Audio libraries: `numpy`, `scipy`, `soundfile`, `tqdm`

### Installing the Denoiser (Windows PowerShell)
Clone Eloi Moliner's `denoising-historical-recordings` repository and download the pre-trained checkpoint. 

> **Note for Windows Users:** PowerShell aliases `wget` to `Invoke-WebRequest` (which does not save files to disk by default) and lacks the Linux `unzip` command. Use `curl.exe` and `Expand-Archive` instead:

```powershell
# 1. From the root of this repository, move to its parent directory (the folder where you want to clone the denoiser)
cd ..

# 2. Clone the denoiser repository
git clone https://github.com/eloimoliner/denoising-historical-recordings.git
cd denoising-historical-recordings

# 3. Copy the setup files into the denoiser root, replacing files with the same names
Copy-Item -Path "..\audio\setupFiles\*" -Destination "." -Recurse -Force

# 4. Install required Python packages
pip install -r requirements.txt
pip install soundfile scipy numpy tqdm

# 5. Download the pre-trained weights using curl.exe (-L follows GitHub redirects)
curl.exe -L "https://github.com/eloimoliner/denoising-historical-recordings/releases/download/v0.0/checkpoint.zip" -o checkpoint.zip

# 6. Extract the checkpoint archive into the target directory
mkdir -Force .\experiments\trained_model
Expand-Archive -Path .\checkpoint.zip -DestinationPath .\experiments\trained_model\
```