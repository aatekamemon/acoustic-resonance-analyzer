"""Generate realistic synthetic damped-resonance WAV files for testing."""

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
    noise_level: float = 0.002,
    metallic: bool = False,
) -> Path:
    """Create a synthetic WAV with 2s silence + realistic mallet strike + damped ring-down."""
    rng = np.random.default_rng(42)
    n_noise = int(noise_sec * sample_rate)
    n_ring = int(ring_sec * sample_rate)

    t_ring = np.arange(n_ring) / sample_rate
    # Smooth 3 ms attack + brief 15 ms mallet impact transient
    attack = 1.0 - np.exp(-t_ring / 0.003)
    impact_thud = (
        0.35
        * np.exp(-t_ring / 0.006)
        * np.sin(2.0 * np.pi * (f0_hz * 0.45) * t_ring)
    )

    ring = attack * (
        0.80 * np.exp(-t_ring / tau_s) * np.sin(2.0 * np.pi * f0_hz * t_ring)
        + 0.25 * np.exp(-t_ring / (tau_s * 0.75)) * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t_ring)
        + 0.10 * np.exp(-t_ring / (tau_s * 0.55)) * np.sin(2.0 * np.pi * (3.0 * f0_hz) * t_ring)
    )

    if metallic:
        # Subtle higher metallic shimmer overtones for iron/steel
        ring += attack * (
            0.12 * np.exp(-t_ring / (tau_s * 0.8)) * np.sin(2.0 * np.pi * (2.756 * f0_hz) * t_ring)
            + 0.06 * np.exp(-t_ring / (tau_s * 0.5)) * np.sin(2.0 * np.pi * (5.404 * f0_hz) * t_ring)
        )

    signal = np.concatenate([np.zeros(n_noise), impact_thud + ring])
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
    parser.add_argument("--metallic", action="store_true", help="Add metallic overtones")
    args = parser.parse_args()
    generate_synthetic_ring(
        output_path=args.out,
        f0_hz=args.f0,
        tau_s=args.tau,
        metallic=args.metallic,
    )


if __name__ == "__main__":
    main()
