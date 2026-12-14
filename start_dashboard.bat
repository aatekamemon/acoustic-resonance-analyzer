@echo off
cd /d "%~dp0"
echo Starting Acoustic Resonance Analyzer Dashboard...
".venv\Scripts\streamlit.exe" run dashboard.py
pause
