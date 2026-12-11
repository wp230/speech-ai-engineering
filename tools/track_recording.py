"""Measure an acoustic F0 candidate and its periodicity every 10 ms."""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from pitch_candidates import measure


def track(path, offset_ms=16):
    samples, rate = sf.read(path)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Expected one finite mono waveform.")
    divisor = math.gcd(rate, 16000)
    samples = resample_poly(samples, 16000 // divisor, rate // divisor)
    half = 320  # 20 ms either side of the frame center
    for row, center in enumerate(range(16 * offset_ms, len(samples), 160)):
        if center < half:
            continue
        if center + half > len(samples):
            break
        frame = samples[center - half:center + half]
        estimate = measure(frame, 16000, .020, 40, interpolate=True)
        yield (row, center / 16000, estimate.get("early_score", 0.),
               estimate.get("early_hz", 0.), estimate.get("interpolated_hz", 0.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--threshold", type=float, default=.70)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Use a periodicity threshold between zero and one.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("row", "center_s", "periodicity", "candidate_hz", "accepted_hz", "interpolated_hz"))
    for row, center, score, hz, interpolated in track(args.wav):
        accepted = f"{hz:.3f}" if hz and score >= args.threshold else ""
        writer.writerow((row, f"{center:.3f}", f"{score:.6f}", f"{hz:.3f}", accepted,
                         f"{interpolated:.3f}" if accepted else ""))


if __name__ == "__main__":
    main()
