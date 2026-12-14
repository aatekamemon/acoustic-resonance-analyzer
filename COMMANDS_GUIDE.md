# Acoustic Resonance Analyzer — Quick Commands Guide

**Project Folder:** `E:\flutter_udemy\acoustic-resonance-analyzer`

---

## 0. Easiest Way — Use the Dashboard (No Terminal Commands Needed!)
1. Open the folder `E:\flutter_udemy\acoustic-resonance-analyzer` in File Explorer.
2. **Double-click `start_dashboard.bat`**.
3. Your browser will open automatically with the dashboard where you can **Upload a `.wav` file** or **Record live from the mic**, view all **4 wave graphs & metrics**, and **Download the PNG report**.

*(Or, if you prefer using the terminal, follow Steps 1–5 below.)*

---

## 1. Always Run This First (Open Folder & Activate Python)
Open PowerShell (or VS Code Terminal) and run:
```powershell
cd E:\flutter_udemy\acoustic-resonance-analyzer
.venv\Scripts\Activate.ps1
```
*(You should see `(.venv)` at the start of the line.)*

---

## 2. Record a Live Sound (Using Laptop Mic)
```powershell
python record_wav.py samples/trial_01.wav
```
- **Step 1:** Stay silent for **2 seconds** (records background noise).
- **Step 2:** When it says `STRIKE NOW!`, tap/drop the object once and let it ring for **4 seconds**.
- Your audio is saved as `samples\trial_01.wav`.

> **Tip:** Keep the mic 5–10 cm away and don't hit too hard. If you see `Warning: Signal clipped!`, move the mic slightly further back and record again.

---

## 3. Use an Already-Recorded Audio File (From Phone)
1. Copy your **`.wav`** file into `E:\flutter_udemy\acoustic-resonance-analyzer\samples\` (for example: `my_audio.wav`).
2. Skip Step 2 and directly run one of the analysis commands in Step 4 below (replacing `samples/trial_01.wav` with `samples/my_audio.wav`).

> **Important:** Always use **`.wav`** format, **not `.mp3`** (MP3 compression distorts the sound decay).

---

## 4. Analyze the Sound & Show Wave Graphs
All 3 options generate the **same 4 wave graphs** and save a PNG image (`resonance_report.png`). Pick the one that matches your test:

### Option A — General Test *(Recommended for quick testing)*
Converts sound to waves, detects resonant frequencies, and computes Q-factor. **No measurements needed.**
```powershell
python analyze_resonance.py samples/trial_01.wav --show
```

### Option B — Hollow Pipe Experiment
Same wave graphs + calculates **Speed of Sound** & **End-Correction** from the pipe's size:
```powershell
python analyze_resonance.py samples/trial_01.wav --mode pipe --length 0.50 --diameter 0.025 --temp 25 --show
```
- `--length`: Pipe length in **meters** (e.g., `0.50` = 50 cm)
- `--diameter`: Pipe inner diameter in **meters** (e.g., `0.025` = 2.5 cm)
- `--temp`: Room temperature in **°C** (e.g., `25`)

### Option C — Metal Bar Experiment
Same wave graphs + calculates **Young's Modulus (stiffness)** of the metal:
```powershell
python analyze_resonance.py samples/trial_01.wav --mode bar --length 0.30 --thickness 0.005 --material steel --show
```
- `--length`: Bar length in **meters** (e.g., `0.30` = 30 cm)
- `--thickness`: Bar thickness (or rod diameter) in **meters** (e.g., `0.005` = 5 mm)
- `--material`: Choose `steel`, `aluminium`, `brass`, or `copper`

> **Tip:** To save the PNG with a custom name instead of overwriting `resonance_report.png`, add `--plot samples/my_graph.png` at the end.

---

## 5. Summarize Multiple Trials (e.g. 5 Lab Recordings)
After saving multiple `.wav` files (`trial_01.wav` to `trial_05.wav`) inside `samples\`, run:
```powershell
python batch_trials.py samples/ --csv batch_results.csv
```
This calculates the **Mean ± Standard Deviation** across all trials and saves a table to `batch_results.csv`.
