"""Map a reference time to query frame centers for two short mono WAVs."""

import argparse
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist

from digit_dtw import accumulate, best_path, frame_features, straight_path


def read_features(path, stop):
    samples, rate = sf.read(path, dtype="float64")
    if samples.ndim != 1 or not np.all(np.isfinite(samples)):
        raise ValueError(f"{path}: choose a finite mono recording")
    if stop is not None:
        if not 0 < stop <= len(samples) / rate:
            raise ValueError(f"{path}: stop must be inside the file")
        samples = samples[: round(stop * rate)]
    factor = gcd(rate, 8000)
    x = resample_poly(samples, 8000 // factor, rate // factor)
    if len(x) < 200:
        raise ValueError(f"{path}: need at least one 25 ms frame")
    feats = frame_features(x)
    centers = (np.arange(len(feats)) * 80 + 99.5) / 8000
    return feats, centers, len(samples) / rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("query", type=Path)
    parser.add_argument(
        "--at", type=float, nargs="+", required=True, help="Reference times in seconds"
    )
    parser.add_argument(
        "--ref-stop", type=float, help="End of reference excerpt, seconds"
    )
    parser.add_argument(
        "--query-stop", type=float, help="End of query excerpt, seconds"
    )
    parser.add_argument(
        "--band", type=float, help="Maximum difference in fraction of frames elapsed"
    )
    args = parser.parse_args()
    if args.band is not None and not 0 <= args.band <= 1:
        parser.error("--band must lie between zero and one")
    try:
        ref, ref_centers, ref_duration = read_features(args.reference, args.ref_stop)
        query, q_centers, _ = read_features(args.query, args.query_stop)
    except ValueError as error:
        parser.error(str(error))
    if not all(0 <= point < ref_duration for point in args.at):
        parser.error("--at must lie within the reference excerpt")
    cost = cdist(query, ref)
    paths = {
        "fixed": straight_path(*cost.shape),
        "DTW": best_path(cost, accumulate(cost)),
    }
    if args.band is not None:
        query_progress = np.linspace(0, 1, len(query))
        ref_progress = np.linspace(0, 1, len(ref))
        allowed = abs(query_progress[:, None] - ref_progress) <= args.band
        bounded = np.where(allowed, cost, np.inf)
        total = accumulate(bounded)
        if not np.isfinite(total[-1, -1]):
            parser.error("No complete path fits this band")
        paths["banded"] = best_path(bounded, total)
    print("query x reference frames", cost.shape)
    print(
        "ref_requested_s ref_center_s method query_first_s query_median_s query_last_s"
    )
    for point in args.at:
        frame = np.argmin(abs(ref_centers - point))
        for name, p in paths.items():
            centers = q_centers[p[p[:, 1] == frame, 0]]
            print(
                f"{point:.4f} {ref_centers[frame]:.4f} {name} "
                f"{centers[0]:.4f} {np.median(centers):.4f} {centers[-1]:.4f}"
            )


if __name__ == "__main__":
    main()
