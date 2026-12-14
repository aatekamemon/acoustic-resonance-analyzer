"""Streamlit dashboard for Acoustic Spectroscopy & Resonance Analysis."""

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import streamlit as st

from analyze_resonance import analyze_wav
from physics_models import (
    MATERIAL_DENSITIES,
    analyze_free_free_bar,
    analyze_open_open_pipe,
)
from record_wav import list_input_devices

st.set_page_config(
    page_title="Acoustic Resonance Analyzer",
    page_icon="🔊",
    layout="wide",
)

st.title("🔊 Acoustic Spectroscopy & Resonance Analyzer")
st.markdown(
    "**M.Sc. Physics Major Project** — *By Tanvira Rathod*  \n"
    "Convert impact sound (`.wav`) into time-domain waveforms, "
    "FFT power spectra, Hilbert decay envelopes, and Q-factor measurements."
)
st.divider()

# Sidebar configuration
st.sidebar.header("Experiment Settings")
mode = st.sidebar.selectbox(
    "Analysis Mode",
    ["General (Waves & Q-Factor)", "Open-Open Pipe", "Free-Free Metal Bar"],
)

pipe_length = pipe_diameter = pipe_temp = None
bar_length = bar_thickness = bar_density = None
bar_section = "rectangular"

if mode == "Open-Open Pipe":
    st.sidebar.subheader("Pipe Parameters")
    pipe_length = st.sidebar.number_input("Pipe Length L (m)", min_value=0.05, value=0.50, step=0.01)
    pipe_diameter = st.sidebar.number_input("Inner Diameter D (m)", min_value=0.005, value=0.025, step=0.005)
    pipe_temp = st.sidebar.number_input("Room Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5)
elif mode == "Free-Free Metal Bar":
    st.sidebar.subheader("Metal Bar Parameters")
    bar_length = st.sidebar.number_input("Bar Length L (m)", min_value=0.05, value=0.30, step=0.01)
    bar_thickness = st.sidebar.number_input("Thickness / Diameter (m)", min_value=0.001, value=0.005, step=0.001, format="%.4f")
    material = st.sidebar.selectbox("Material", list(MATERIAL_DENSITIES.keys()))
    bar_density = st.sidebar.number_input("Density (kg/m³)", min_value=100.0, value=float(MATERIAL_DENSITIES[material]), step=50.0)
    bar_section = st.sidebar.selectbox("Cross Section", ["rectangular", "cylindrical"])

bandwidth_hz = st.sidebar.slider("Bandpass Filter Half-Width (Hz)", min_value=5.0, max_value=50.0, value=15.0, step=1.0)

with st.sidebar.expander("Frequency & Window Range", expanded=False):
    min_freq_hz = st.number_input("Min Frequency (Hz)", min_value=20.0, max_value=9000.0, value=20.0, step=50.0)
    max_freq_hz = st.number_input("Max Frequency (Hz)", min_value=50.0, max_value=20000.0, value=10000.0, step=100.0)
    max_duration_s = st.number_input("Analysis Window (s)", min_value=0.3, max_value=10.0, value=5.0, step=0.2)

# Input section
st.subheader("1. Audio Input")
with st.container(border=True):
    tab_upload, tab_record = st.tabs(["Upload .WAV File", "Live Microphone Record"])

    if "active_wav" not in st.session_state:
        st.session_state["active_wav"] = None

    with tab_upload:
        uploaded = st.file_uploader("Upload an uncompressed .wav recording", type=["wav"])
        if uploaded is not None:
            file_sig = (uploaded.name, uploaded.size)
            if st.session_state.get("last_upload_sig") != file_sig:
                temp_dir = Path(tempfile.gettempdir()) / "acoustic_resonance_uploads"
                temp_dir.mkdir(parents=True, exist_ok=True)
                wav_path = temp_dir / uploaded.name
                wav_path.write_bytes(uploaded.getvalue())
                st.session_state["last_upload_sig"] = file_sig
                st.session_state["active_wav"] = str(wav_path)

    with tab_record:
        st.markdown("**Record with Device Microphone** — Tap the mic icon, stay quiet 2s, strike the object, then tap stop.")
        browser_audio = st.audio_input("Record impact sound (.wav)")
        if browser_audio is not None:
            audio_bytes = browser_audio.getvalue()
            if st.session_state.get("last_browser_len") != len(audio_bytes):
                temp_dir = Path(tempfile.gettempdir()) / "acoustic_resonance_uploads"
                temp_dir.mkdir(parents=True, exist_ok=True)
                wav_path = temp_dir / "browser_recording.wav"
                wav_path.write_bytes(audio_bytes)
                st.session_state["last_browser_len"] = len(audio_bytes)
                st.session_state["active_wav"] = str(wav_path)

        input_devices = list_input_devices()
        if input_devices:
            with st.expander("Local PC Timed Recorder (Auto 2s + 2s)", expanded=False):
                device_labels = ["System Default Microphone"] + [
                    f"{idx}: {name}" for idx, name in input_devices
                ]
                choice = st.selectbox("Microphone Input Device", device_labels)
                selected_device = None if choice == "System Default Microphone" else int(choice.split(":", 1)[0])

                col_r1, col_r2 = st.columns(2)
                noise_sec = col_r1.number_input("Silence / Noise Floor (s)", min_value=0.5, max_value=5.0, value=2.0, step=0.5)
                ring_sec = col_r2.number_input("Ring-Down Capture (s)", min_value=1.0, max_value=10.0, value=2.0, step=0.5)

                if st.button("Start Recording", type="primary"):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_wav = Path(f"samples/live_{timestamp}.wav")
                    cmd = [
                        sys.executable,
                        str(Path(__file__).with_name("record_wav.py")),
                        str(out_wav),
                        "--noise-sec",
                        str(float(noise_sec)),
                        "--ring-sec",
                        str(float(ring_sec)),
                    ]
                    if selected_device is not None:
                        cmd.extend(["--device", str(selected_device)])

                    try:
                        with st.spinner(f"Recording {noise_sec + ring_sec:.1f}s... Stay quiet for {noise_sec:.1f}s, then strike!"):
                            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                        if proc.returncode != 0:
                            err_msg = (proc.stderr or proc.stdout or "Unknown recording error").strip()
                            st.error(f"Recording failed: {err_msg}")
                        else:
                            st.session_state["active_wav"] = str(out_wav.resolve())
                            st.success(f"Recorded and saved to {out_wav}")
                    except Exception as rec_exc:
                        st.error(f"Recording failed: {rec_exc}")

active_wav = st.session_state.get("active_wav")

if active_wav and Path(active_wav).exists():
    st.subheader(f"2. Resonance Summary — `{Path(active_wav).name}`")
    st.audio(active_wav)

    plot_path = Path(tempfile.gettempdir()) / "acoustic_resonance_dashboard_plot.png"
    try:
        metrics = analyze_wav(
            active_wav,
            bandwidth_hz=float(bandwidth_hz),
            min_freq_hz=float(min_freq_hz),
            max_freq_hz=float(max(min_freq_hz + 20.0, max_freq_hz)),
            max_duration_s=float(max_duration_s),
            output_plot=plot_path,
            show_plot=False,
        )

        with st.container(border=True):
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Fundamental f₀", f"{metrics.f0_hz:.2f} Hz")
            m2.metric("Decay Time τ", f"{metrics.tau_s:.3f} s")
            m3.metric("Q (Time Domain)", f"{metrics.q_time_domain:.1f}")
            m4.metric("Q (Freq Domain)", f"{metrics.q_freq_domain:.1f}")
            m5.metric("Q Agreement", f"{metrics.q_agreement_pct:.1f}%")

            st.caption(
                f"Sample Rate: {metrics.sample_rate} Hz | Impact: {metrics.impact_time_s:.3f}s | "
                f"Window: [{metrics.trim_start_s:.3f}s, {metrics.trim_end_s:.3f}s] | SNR: {metrics.snr_db:.1f} dB | "
                f"FWHM (-3 dB): {metrics.fwhm_hz:.3f} Hz"
            )

        if mode == "Open-Open Pipe":
            pipe_res = analyze_open_open_pipe(
                metrics.resonant_freqs_hz,
                length_m=pipe_length,
                diameter_m=pipe_diameter,
                temp_c=float(pipe_temp),
            )
            st.info(
                f"**Open-Open Pipe Results:** Theoretical $v(T)$ = **{pipe_res.theoretical_speed_m_s:.2f} m/s** | "
                f"Experimental $v$ = **{pipe_res.experimental_speed_m_s:.2f} m/s** | "
                f"Mode Spacing = **{pipe_res.experimental_slope_hz:.2f} Hz** | "
                f"Exp End-Correction $\\Delta L$ = **{pipe_res.experimental_end_correction_m * 100:.2f} cm** "
                f"(Theoretical $0.6D$ = **{pipe_res.theoretical_end_correction_m * 100:.2f} cm**)"
            )
        elif mode == "Free-Free Metal Bar":
            bar_res = analyze_free_free_bar(
                f1_hz=metrics.f0_hz,
                length_m=float(bar_length),
                thickness_m=float(bar_thickness),
                density_kg_m3=float(bar_density),
                cross_section=bar_section,
            )
            st.info(
                f"**Free-Free Metal Bar Results:** Young's Modulus $Y$ = **{bar_res.youngs_modulus_gpa:.2f} GPa** "
                f"(Density: {bar_res.density_kg_m3:.0f} kg/m³, {bar_res.cross_section})"
            )

        st.subheader("3. Waveforms & Spectral Plots")
        st.image(str(plot_path), width="stretch")

        col_d1, col_d2 = st.columns([1, 3])
        col_d1.download_button(
            label="Download PNG Report",
            data=plot_path.read_bytes(),
            file_name=f"{Path(active_wav).stem}_report.png",
            mime="image/png",
        )
        with col_d2.expander("Detected Resonant Frequencies (Hz)"):
            st.write(np.round(metrics.resonant_freqs_hz, 2).tolist())

    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
else:
    st.info("Upload a .wav file or record from your microphone above to view the wave plots and resonance metrics.")
