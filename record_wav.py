"""Record uncompressed 44.1 kHz 16-bit PCM WAV audio from a microphone."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.io import wavfile


def list_input_devices() -> list[tuple[int, str]]:
    """Return available microphone input devices as (index, name)."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        return [
            (idx, dev["name"])
            for idx, dev in enumerate(devices)
            if dev["max_input_channels"] > 0
        ]
    except Exception:
        return []


def record_impact_wav(
    output_path: str | Path,
    noise_floor_sec: float = 2.0,
    ring_down_sec: float = 2.0,
    sample_rate: int = 44100,
    device: int | None = None,
) -> Path:
    """Record ambient noise floor followed by impact ring-down to an uncompressed WAV."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is required for live recording. Install it with: pip install sounddevice"
        ) from exc

    total_sec = noise_floor_sec + ring_down_sec
    print(f"Preparing to record {total_sec:.1f}s at {sample_rate} Hz (16-bit PCM WAV)...")
    print(f"Step 1: Keep quiet for {noise_floor_sec:.1f}s (capturing noise floor)...")

    sd.stop()
    recording = sd.rec(
        int(total_sec * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device,
    )

    time.sleep(noise_floor_sec)
    print(f"Step 2: STRIKE NOW! Recording ring-down for {ring_down_sec:.1f}s...")
    sd.wait()

    audio = np.squeeze(recording)
    peak = float(np.max(np.abs(audio)))
    if peak == 0.0:
        raise RuntimeError(
            "Microphone recorded 100% silence (all zeros). Check that your mic is unmuted, "
            "Windows Microphone Privacy allows desktop apps, or select a different input device."
        )
    if peak > 0.99:
        print("Warning: Signal clipped! Move microphone slightly further away.")

    pcm_int16 = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), sample_rate, pcm_int16)
    print(f"Saved uncompressed WAV: {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Record impact sound to uncompressed WAV")
    parser.add_argument("output", nargs="?", default="samples/trial_01.wav", help="Output WAV path")
    parser.add_argument("--noise-sec", type=float, default=2.0, help="Initial silence seconds")
    parser.add_argument("--ring-sec", type=float, default=2.0, help="Ring-down seconds")
    parser.add_argument("--rate", type=int, default=44100, help="Sample rate (44100 or 48000)")
    parser.add_argument("--device", type=int, default=None, help="Optional input device index")
    args = parser.parse_args()

    record_impact_wav(
        output_path=args.output,
        noise_floor_sec=args.noise_sec,
        ring_down_sec=args.ring_sec,
        sample_rate=args.rate,
        device=args.device,
    )


if __name__ == "__main__":
    main()
