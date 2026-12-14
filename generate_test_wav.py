"""Generate a synthetic damped-resonance WAV file for pipeline verification."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def generate_synthetic_ring(
    output_path: str | Path = "samples/synthetic_ring.wav",
    sample_rate: int = 44100,
    noise_sec: float = 2.0,
    ring_sec: float = 4.0,
    f0_hz: float = 440.0,
    tau_s: float = 0.85,
    noise_level: float = 0.004,
) -> Path:
    """Create a synthetic WAV with 2s silence + damped harmonic ring-down."""
    rng = np.random.default_rng(42)
    n_noise = int(noise_sec * sample_rate)
    n_ring = int(ring_sec * sample_rate)

    t_ring = np.arange(n_ring) / sample_rate
    # Fundamental + 2nd harmonic + 3rd harmonic with realistic decay
    ring = (
        0.75 * np.exp(-t_ring / tau_s) * np.sin(2.0 * np.pi * f0_hz * t_ring)
        + 0.30 * np.exp(-t_ring / (tau_s * 0.7)) * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t_ring)
        + 0.15 * np.exp(-t_ring / (tau_s * 0.5)) * np.sin(2.0 * np.pi * (3.0 * f0_hz) * t_ring)
    )

    signal = np.concatenate([np.zeros(n_noise), ring])
    signal += rng.normal(0.0, noise_level, size=len(signal))
    signal = signal / np.max(np.abs(signal)) * 0.9

    pcm_int16 = np.int16(signal * 32767)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), sample_rate, pcm_int16)

    expected_q = np.pi * f0_hz * tau_s
    print(f"Generated {out} | f0={f0_hz:.2f} Hz | tau={tau_s:.3f} s | Expected Q={expected_q:.1f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic resonance WAV")
    parser.add_argument("--out", default="samples/synthetic_ring.wav")
    parser.add_argument("--f0", type=float, default=440.0)
    parser.add_argument("--tau", type=float, default=0.85)
    args = parser.parse_args()
    generate_synthetic_ring(output_path=args.out, f0_hz=args.f0, tau_s=args.tau)


if __name__ == "__main__":
    main()
