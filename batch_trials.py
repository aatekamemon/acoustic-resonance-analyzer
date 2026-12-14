"""Batch-analyze multiple trial WAV files and compute mean ± standard uncertainty."""

import argparse
import csv
from pathlib import Path

import numpy as np

from analyze_resonance import analyze_wav


def run_batch(
    folder: str | Path,
    pattern: str = "*.wav",
    csv_out: str | Path = "batch_results.csv",
) -> None:
    """Analyze all matching WAV files in a folder and summarize statistics."""
    wav_files = sorted(Path(folder).glob(pattern))
    if not wav_files:
        raise FileNotFoundError(f"No files matching '{pattern}' found in '{folder}'.")

    rows = []
    f0_list, q_time_list, q_freq_list, tau_list = [], [], [], []

    for wav_path in wav_files:
        metrics = analyze_wav(wav_path)
        f0_list.append(metrics.f0_hz)
        q_time_list.append(metrics.q_time_domain)
        q_freq_list.append(metrics.q_freq_domain)
        tau_list.append(metrics.tau_s)
        rows.append(
            {
                "file": wav_path.name,
                "f0_hz": round(metrics.f0_hz, 3),
                "tau_s": round(metrics.tau_s, 4),
                "fwhm_hz": round(metrics.fwhm_hz, 4),
                "q_time": round(metrics.q_time_domain, 2),
                "q_freq": round(metrics.q_freq_domain, 2),
                "q_agreement_pct": round(metrics.q_agreement_pct, 1),
                "snr_db": round(metrics.snr_db, 1),
            }
        )

    out_path = Path(csv_out)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def _stats(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        return mean, std

    f0_m, f0_s = _stats(f0_list)
    qt_m, qt_s = _stats(q_time_list)
    qf_m, qf_s = _stats(q_freq_list)
    tau_m, tau_s = _stats(tau_list)

    print(f"=== Batch Summary ({len(wav_files)} trials) ===")
    print(f"f0 (Hz)         : {f0_m:.2f} ± {f0_s:.2f}")
    print(f"Tau (s)         : {tau_m:.4f} ± {tau_s:.4f}")
    print(f"Q (Time Domain) : {qt_m:.2f} ± {qt_s:.2f}")
    print(f"Q (Freq Domain) : {qf_m:.2f} ± {qf_s:.2f}")
    print(f"Saved CSV       : {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch analyze trial WAV recordings")
    parser.add_argument("folder", help="Directory containing trial WAV files")
    parser.add_argument("--pattern", default="*.wav", help="Glob pattern (default: *.wav)")
    parser.add_argument("--csv", default="batch_results.csv", help="Output CSV path")
    args = parser.parse_args()
    run_batch(args.folder, pattern=args.pattern, csv_out=args.csv)


if __name__ == "__main__":
    main()
