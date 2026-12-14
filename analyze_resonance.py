"""Core WAV acoustic spectroscopy & resonance analysis pipeline."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile
from scipy.optimize import curve_fit
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt
from scipy.signal.windows import tukey

from physics_models import (
    MATERIAL_DENSITIES,
    analyze_free_free_bar,
    analyze_open_open_pipe,
)


@dataclass
class ResonanceMetrics:
    """Extracted spectral and decay metrics for a single WAV recording."""

    filepath: str
    sample_rate: int
    impact_time_s: float
    trim_start_s: float
    trim_end_s: float
    snr_db: float
    resonant_freqs_hz: np.ndarray
    f0_hz: float
    q_time_domain: float
    q_freq_domain: float
    q_agreement_pct: float
    tau_s: float
    tau_err_s: float
    fwhm_hz: float


def load_wav(filepath: str | Path) -> tuple[int, np.ndarray, np.ndarray]:
    """Load an uncompressed WAV file, convert to mono, and normalize to [-1, 1]."""
    sample_rate, data = wavfile.read(str(filepath))
    if data.ndim > 1:
        data = data[:, 0]

    data = data.astype(np.float64)
    max_val = np.max(np.abs(data))
    if max_val == 0:
        raise ValueError(f"Audio file '{filepath}' contains only silence.")
    data = data / max_val
    time = np.arange(len(data)) / sample_rate
    return sample_rate, data, time


def detect_and_trim(
    data: np.ndarray,
    sample_rate: int,
    start_time_s: Optional[float] = None,
    end_time_s: Optional[float] = None,
    transient_skip_ms: float = 20.0,
    noise_floor_sec: float = 1.5,
    max_duration_s: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Locate the impact spike, skip the initial transient, and trim the ring-down."""
    total_duration = len(data) / sample_rate
    noise_samples = min(int(noise_floor_sec * sample_rate), len(data) // 4)
    noise_segment = data[: max(noise_samples, 1)]
    noise_rms = float(np.sqrt(np.mean(noise_segment ** 2))) + 1e-12

    if start_time_s is None:
        # Find first sample exceeding 6x noise floor or 15% of global peak
        threshold = max(6.0 * noise_rms, 0.15 * float(np.max(np.abs(data))))
        above = np.where(np.abs(data) >= threshold)[0]
        impact_idx = int(above[0]) if len(above) > 0 else 0
        impact_time_s = impact_idx / sample_rate
        trim_start_s = impact_time_s + (transient_skip_ms / 1000.0)
    else:
        impact_time_s = start_time_s
        trim_start_s = start_time_s + (transient_skip_ms / 1000.0)

    if end_time_s is None:
        trim_end_s = min(total_duration, trim_start_s + max_duration_s)
    else:
        trim_end_s = min(total_duration, end_time_s)

    start_idx = int(trim_start_s * sample_rate)
    end_idx = int(trim_end_s * sample_rate)
    if end_idx <= start_idx + 10:
        raise ValueError("Trimmed audio segment is too short for analysis.")

    sig_trimmed = data[start_idx:end_idx]
    t_trimmed = np.arange(len(sig_trimmed)) / sample_rate

    sig_rms = float(np.sqrt(np.mean(sig_trimmed ** 2))) + 1e-12
    snr_db = float(20.0 * np.log10(sig_rms / noise_rms))
    return sig_trimmed, t_trimmed, impact_time_s, trim_start_s, trim_end_s, snr_db


def compute_fft_spectrum(
    sig: np.ndarray,
    sample_rate: int,
    zero_pad_factor: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Tukey window + zero-padding and compute FFT magnitude and power spectrum."""
    # Tukey (alpha=0.05) avoids attenuating t=0 where exponential decay energy is highest
    window = tukey(len(sig), alpha=0.05)
    n_fft = len(sig) * zero_pad_factor
    yf = np.abs(rfft(sig * window, n=n_fft))
    xf = rfftfreq(n_fft, 1.0 / sample_rate)
    power = yf ** 2
    return xf, yf, power


def detect_resonant_peaks(
    xf: np.ndarray,
    power: np.ndarray,
    height_ratio: float = 0.10,
    min_distance_hz: float = 20.0,
    min_freq_hz: float = 20.0,
    max_freq_hz: Optional[float] = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify resonant peaks above a relative power threshold."""
    mask = xf >= min_freq_hz
    if max_freq_hz is not None:
        mask &= xf <= max_freq_hz

    offset = int(np.argmax(mask))
    xf_search = xf[mask]
    power_search = power[mask]

    freq_step = float(xf_search[1] - xf_search[0])
    min_dist_bins = max(1, int(min_distance_hz / freq_step))
    peaks, _ = find_peaks(
        power_search,
        height=float(np.max(power_search)) * height_ratio,
        distance=min_dist_bins,
    )
    if len(peaks) == 0:
        raise ValueError("No resonant peaks detected. Check audio signal or threshold.")
    global_peaks = peaks + offset
    return xf[global_peaks], global_peaks


def compute_q_frequency_domain(
    xf: np.ndarray,
    power: np.ndarray,
    peak_idx: int,
) -> tuple[float, float, float, float, float]:
    """Compute Q-factor from -3 dB Full Width at Half Maximum (Q = f0 / delta_f_FWHM)."""
    f0 = float(xf[peak_idx])
    half_max = float(power[peak_idx]) * 0.5

    left_idx = peak_idx
    while left_idx > 0 and power[left_idx] > half_max:
        left_idx -= 1

    right_idx = peak_idx
    while right_idx < len(power) - 1 and power[right_idx] > half_max:
        right_idx += 1

    # Linear interpolation for sub-bin FWHM accuracy
    if left_idx < peak_idx and power[left_idx + 1] != power[left_idx]:
        frac = (half_max - power[left_idx]) / (power[left_idx + 1] - power[left_idx])
        f_left = float(xf[left_idx] + frac * (xf[left_idx + 1] - xf[left_idx]))
    else:
        f_left = float(xf[left_idx])

    if right_idx > peak_idx and power[right_idx - 1] != power[right_idx]:
        frac = (half_max - power[right_idx]) / (power[right_idx - 1] - power[right_idx])
        f_right = float(xf[right_idx] - frac * (xf[right_idx] - xf[right_idx - 1]))
    else:
        f_right = float(xf[right_idx])

    fwhm = max(f_right - f_left, float(xf[1] - xf[0]))
    q_freq = f0 / fwhm
    return q_freq, f0, fwhm, f_left, f_right


def _exp_decay(t: np.ndarray, a0: float, tau: float, c: float) -> np.ndarray:
    return a0 * np.exp(-t / tau) + c


def compute_q_time_domain(
    sig: np.ndarray,
    t: np.ndarray,
    sample_rate: int,
    f0: float,
    bandwidth_hz: float = 15.0,
) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Bandpass-filter fundamental mode, extract Hilbert envelope, and fit exponential decay."""
    nyquist = 0.5 * sample_rate
    lowcut = max(1.0, f0 - bandwidth_hz)
    highcut = min(nyquist * 0.98, f0 + bandwidth_hz)
    if lowcut >= highcut:
        lowcut = max(1.0, f0 * 0.8)
        highcut = min(nyquist * 0.98, f0 * 1.2)

    sos = butter(4, [lowcut / nyquist, highcut / nyquist], btype="band", output="sos")
    filtered_sig = sosfiltfilt(sos, sig)
    envelope = np.abs(hilbert(filtered_sig))

    # Skip tiny edge segments where bandpass/Hilbert edge transients occur
    edge_samples = min(int(0.02 * sample_rate), len(t) // 20)
    t_fit = t[edge_samples : len(t) - edge_samples] - t[edge_samples]
    env_fit = envelope[edge_samples : len(envelope) - edge_samples]

    p0 = [float(np.max(env_fit)), 0.3, float(np.min(env_fit))]
    popt, pcov = curve_fit(
        _exp_decay,
        t_fit,
        env_fit,
        p0=p0,
        bounds=([0.0, 1e-4, 0.0], [np.inf, 60.0, np.inf]),
        maxfev=5000,
    )
    a0_fit, tau_fit, c_fit = [float(v) for v in popt]
    tau_err = float(np.sqrt(np.diag(pcov))[1])
    # Evaluate fit only for non-negative time relative to edge_samples to avoid blow-up at t=0
    t_eval = np.maximum(t - t[edge_samples], 0.0)
    fitted_env = _exp_decay(t_eval, a0_fit, tau_fit, c_fit)
    q_time = float(np.pi * f0 * tau_fit)
    return q_time, tau_fit, tau_err, a0_fit, c_fit, filtered_sig, envelope, fitted_env


def analyze_wav(
    filepath: str | Path,
    start_time_s: Optional[float] = None,
    end_time_s: Optional[float] = None,
    bandwidth_hz: float = 15.0,
    min_freq_hz: float = 20.0,
    max_freq_hz: float = 10000.0,
    max_duration_s: float = 5.0,
    output_plot: Optional[str | Path] = None,
    show_plot: bool = False,
) -> ResonanceMetrics:
    """Run the full acoustic spectroscopy pipeline on a WAV file."""
    sample_rate, data, time = load_wav(filepath)
    sig_trimmed, t_trimmed, impact_s, trim_start_s, trim_end_s, snr_db = detect_and_trim(
        data,
        sample_rate,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
        max_duration_s=max_duration_s,
    )

    xf, _, power = compute_fft_spectrum(sig_trimmed, sample_rate)
    resonant_freqs, peak_indices = detect_resonant_peaks(
        xf, power, min_freq_hz=min_freq_hz, max_freq_hz=max_freq_hz
    )

    # Pick lowest-frequency peak that has at least 25% of max power (avoids weak low-freq hum)
    max_power = float(np.max(power[peak_indices]))
    strong_peaks = [int(idx) for idx in peak_indices if power[idx] >= 0.25 * max_power]
    f0_idx = strong_peaks[0] if strong_peaks else int(peak_indices[np.argmax(power[peak_indices])])
    q_freq, f0, fwhm, f_left, f_right = compute_q_frequency_domain(xf, power, f0_idx)
    (
        q_time,
        tau_fit,
        tau_err,
        _,
        _,
        filtered_sig,
        envelope,
        fitted_env,
    ) = compute_q_time_domain(sig_trimmed, t_trimmed, sample_rate, f0, bandwidth_hz)

    q_agreement = 100.0 * (1.0 - abs(q_time - q_freq) / max(q_time, q_freq))

    metrics = ResonanceMetrics(
        filepath=str(filepath),
        sample_rate=sample_rate,
        impact_time_s=impact_s,
        trim_start_s=trim_start_s,
        trim_end_s=trim_end_s,
        snr_db=snr_db,
        resonant_freqs_hz=resonant_freqs,
        f0_hz=f0,
        q_time_domain=q_time,
        q_freq_domain=q_freq,
        q_agreement_pct=q_agreement,
        tau_s=tau_fit,
        tau_err_s=tau_err,
        fwhm_hz=fwhm,
    )

    if output_plot is not None or show_plot:
        _plot_results(
            time=time,
            data=data,
            t_trimmed=t_trimmed,
            sig_trimmed=sig_trimmed,
            xf=xf,
            power=power,
            resonant_freqs=resonant_freqs,
            peak_indices=peak_indices,
            f_left=f_left,
            f_right=f_right,
            filtered_sig=filtered_sig,
            envelope=envelope,
            fitted_env=fitted_env,
            sample_rate=sample_rate,
            metrics=metrics,
            output_plot=output_plot,
            show_plot=show_plot,
        )

    return metrics


def _plot_results(
    time: np.ndarray,
    data: np.ndarray,
    t_trimmed: np.ndarray,
    sig_trimmed: np.ndarray,
    xf: np.ndarray,
    power: np.ndarray,
    resonant_freqs: np.ndarray,
    peak_indices: np.ndarray,
    f_left: float,
    f_right: float,
    filtered_sig: np.ndarray,
    envelope: np.ndarray,
    fitted_env: np.ndarray,
    sample_rate: int,
    metrics: ResonanceMetrics,
    output_plot: Optional[str | Path],
    show_plot: bool,
) -> None:
    """Generate a 4-panel summary figure for the MSc Physics report."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(
        f"Acoustic Spectroscopy: {Path(metrics.filepath).name} | "
        f"f0 = {metrics.f0_hz:.2f} Hz | Q_time = {metrics.q_time_domain:.1f} | "
        f"Q_freq = {metrics.q_freq_domain:.1f}",
        fontsize=12,
        fontweight="bold",
    )

    # 1. Full Waveform
    ax = axes[0, 0]
    ax.plot(time, data, color="#4B5563", linewidth=0.6, label="Raw Signal")
    ax.axvspan(
        metrics.trim_start_s,
        metrics.trim_end_s,
        color="#3B82F6",
        alpha=0.18,
        label="Analysis Window",
    )
    ax.axvline(metrics.impact_time_s, color="#EF4444", linestyle="--", linewidth=1, label="Impact")
    ax.set_title("1. Time-Domain Waveform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # 2. FFT Power Spectrum
    ax = axes[0, 1]
    max_plot_freq = min(float(resonant_freqs[-1]) * 1.4, float(xf[-1]))
    mask = xf <= max(max_plot_freq, metrics.f0_hz * 2.5)
    ax.plot(xf[mask], power[mask], color="#1D4ED8", linewidth=1.0)
    ax.scatter(
        resonant_freqs,
        power[peak_indices],
        color="#EF4444",
        zorder=5,
        label="Resonant Peaks",
    )
    ax.axvspan(f_left, f_right, color="#F59E0B", alpha=0.25, label=f"FWHM = {metrics.fwhm_hz:.2f} Hz")
    for idx, freq in enumerate(resonant_freqs[:5], start=1):
        ax.annotate(
            f"f{idx}: {freq:.1f} Hz",
            xy=(freq, power[peak_indices[idx - 1]]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_title("2. FFT Power Spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (a.u.)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # 3. Hilbert Envelope & Exponential Fit
    ax = axes[1, 0]
    ax.plot(t_trimmed, filtered_sig, color="#9CA3AF", linewidth=0.5, alpha=0.7, label="Bandpass Filtered")
    ax.plot(t_trimmed, envelope, color="#10B981", linewidth=1.1, label="Hilbert Envelope")
    ax.plot(
        t_trimmed,
        fitted_env,
        color="#DC2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Exp Fit (tau={metrics.tau_s:.3f}±{metrics.tau_err_s:.3f}s)",
    )
    ax.set_title("3. Fundamental Mode Decay & Q-Factor")
    ax.set_xlabel("Time after transient (s)")
    ax.set_ylabel("Amplitude")
    # Zoom x-axis to active decay region so short ring-downs are clearly visible
    ax.set_xlim(0, min(float(t_trimmed[-1]), max(0.6, 5.0 * metrics.tau_s)))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # 4. Spectrogram
    ax = axes[1, 1]
    ax.specgram(sig_trimmed, NFFT=2048, Fs=sample_rate, noverlap=1024, cmap="viridis")
    ax.set_ylim(0, max(max_plot_freq, metrics.f0_hz * 2.5))
    ax.set_title("4. Spectrogram (Frequency Decay)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")

    plt.tight_layout()
    if output_plot is not None:
        plt.savefig(str(output_plot), dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="M.Sc. Physics Acoustic Spectroscopy & Resonance Analyzer"
    )
    parser.add_argument("wav_file", help="Path to uncompressed WAV recording")
    parser.add_argument("--mode", choices=["none", "pipe", "bar"], default="none")
    parser.add_argument("--length", type=float, help="Sample length in meters (pipe or bar)")
    parser.add_argument("--diameter", type=float, help="Pipe inner diameter in meters")
    parser.add_argument("--thickness", type=float, help="Bar thickness/diameter in meters")
    parser.add_argument("--temp", type=float, default=25.0, help="Room temperature in Celsius")
    parser.add_argument(
        "--material",
        choices=list(MATERIAL_DENSITIES.keys()),
        default="steel",
        help="Bar material preset for density",
    )
    parser.add_argument("--density", type=float, help="Custom bar density (kg/m^3)")
    parser.add_argument("--section", choices=["rectangular", "cylindrical"], default="rectangular")
    parser.add_argument("--start", type=float, help="Manual impact start time (s)")
    parser.add_argument("--end", type=float, help="Manual analysis end time (s)")
    parser.add_argument("--bandwidth", type=float, default=15.0, help="Bandpass half-width (Hz)")
    parser.add_argument("--plot", default="resonance_report.png", help="Output PNG plot path")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window")

    args = parser.parse_args()
    metrics = analyze_wav(
        args.wav_file,
        start_time_s=args.start,
        end_time_s=args.end,
        bandwidth_hz=args.bandwidth,
        output_plot=args.plot,
        show_plot=args.show,
    )

    print("=== Acoustic Resonance Analysis ===")
    print(f"File             : {metrics.filepath}")
    print(f"Sample Rate      : {metrics.sample_rate} Hz")
    print(f"Impact / Window  : {metrics.impact_time_s:.3f}s -> [{metrics.trim_start_s:.3f}s, {metrics.trim_end_s:.3f}s]")
    print(f"SNR              : {metrics.snr_db:.1f} dB")
    print(f"Resonant Peaks   : {np.round(metrics.resonant_freqs_hz, 2)} Hz")
    print(f"Fundamental (f0) : {metrics.f0_hz:.2f} Hz")
    print(f"Decay Tau        : {metrics.tau_s:.4f} ± {metrics.tau_err_s:.4f} s")
    print(f"FWHM (-3 dB)     : {metrics.fwhm_hz:.3f} Hz")
    print(f"Q (Time Domain)  : {metrics.q_time_domain:.2f}")
    print(f"Q (Freq Domain)  : {metrics.q_freq_domain:.2f}")
    print(f"Q Agreement      : {metrics.q_agreement_pct:.1f}%")
    print(f"Saved Plot       : {args.plot}")

    if args.mode == "pipe":
        pipe_res = analyze_open_open_pipe(
            metrics.resonant_freqs_hz,
            length_m=args.length,
            diameter_m=args.diameter,
            temp_c=args.temp,
        )
        print("\n--- Open-Open Pipe Results ---")
        print(f"Theoretical v(T) : {pipe_res.theoretical_speed_m_s:.2f} m/s (at {args.temp}°C)")
        print(f"Mode Spacing     : {pipe_res.experimental_slope_hz:.2f} Hz")
        if pipe_res.experimental_speed_m_s is not None:
            print(f"Experimental v   : {pipe_res.experimental_speed_m_s:.2f} m/s")
        if pipe_res.experimental_end_correction_m is not None:
            print(f"Exp End-Corr dL  : {pipe_res.experimental_end_correction_m * 100:.2f} cm")
        if pipe_res.theoretical_end_correction_m is not None:
            print(f"Theo 0.6*D       : {pipe_res.theoretical_end_correction_m * 100:.2f} cm")

    elif args.mode == "bar":
        if args.length is None or args.thickness is None:
            raise ValueError("--length and --thickness are required for --mode bar")
        density = args.density if args.density is not None else MATERIAL_DENSITIES[args.material]
        bar_res = analyze_free_free_bar(
            f1_hz=metrics.f0_hz,
            length_m=args.length,
            thickness_m=args.thickness,
            density_kg_m3=density,
            cross_section=args.section,
        )
        print("\n--- Free-Free Metal Bar Results ---")
        print(f"Material Density : {bar_res.density_kg_m3:.1f} kg/m^3 ({bar_res.cross_section})")
        print(f"Young's Modulus  : {bar_res.youngs_modulus_gpa:.2f} GPa")


if __name__ == "__main__":
    main()
