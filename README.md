# Acoustic Resonance Analyzer

**By Tanvira Rathod**  
Python signal-processing pipeline for **M.Sc. Physics: Acoustic Spectroscopy & Resonance Analysis**.

## Features
- **Uncompressed WAV Analysis (`analyze_resonance.py`)**:
  - Auto-detects impact onset after the ambient noise floor and skips the initial 20 ms transient.
  - Computes Hanning-windowed, 4× zero-padded FFT power spectrum and detects resonant peaks ($f_n$).
  - Calculates Quality Factor ($Q$) via **both** Time Domain ($Q = \pi f_0 \tau$ using Butterworth bandpass + Hilbert envelope + exponential fit) and Frequency Domain ($Q = f_0 / \Delta f_{\text{FWHM}}$).
  - Supports **Open-Open Pipe** mode (speed of sound $v$ and end-correction $\Delta L$) and **Free-Free Metal Bar** mode (Young's modulus $Y$).
  - Generates a 4-panel PNG report (Waveform, FFT Power Spectrum, Decay Fit, Spectrogram).
- **Live Microphone Recording (`record_wav.py`)**: Records 2s noise floor + 4s ring-down directly as 44.1 kHz 16-bit PCM `.wav`.
- **Batch Trial Statistics (`batch_trials.py`)**: Processes multiple trial `.wav` files and outputs Mean $\pm$ Std Dev + CSV summary.
- **Synthetic Test Generator (`generate_test_wav.py`)**: Generates a known damped-resonance `.wav` to verify the pipeline.

## Setup
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Usage

### 1. Test with Synthetic Audio
```powershell
python generate_test_wav.py --out samples/synthetic_ring.wav --f0 440 --tau 0.85
python analyze_resonance.py samples/synthetic_ring.wav --plot samples/synthetic_report.png
```

### 2. Record Live from Microphone
```powershell
python record_wav.py samples/trial_01.wav
```

### 3. Analyze Pipe or Metal Bar
```powershell
# Open-open pipe (length 0.50 m, inner diameter 0.025 m, temp 25°C)
python analyze_resonance.py samples/trial_01.wav --mode pipe --length 0.50 --diameter 0.025 --temp 25

# Free-free steel bar (length 0.30 m, thickness 0.005 m)
python analyze_resonance.py samples/trial_01.wav --mode bar --length 0.30 --thickness 0.005 --material steel
```

### 4. Batch Summarize 5 Trials
```powershell
python batch_trials.py samples/ --csv batch_results.csv
```
