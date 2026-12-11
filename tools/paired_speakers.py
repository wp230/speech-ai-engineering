"""Reweight paired, fixed predictions in the book's two small speaker panels."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from adaptation_report import report


ROOT = Path(__file__).resolve().parents[1] / "experiments"


def digit_counts():
    counts = defaultdict(lambda: [0, 0, 0])
    scores = []
    with (ROOT / "digit-dtw.csv").open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            a = int(row["straight_digit"] == row["digit"])
            b = int(row["dtw_digit"] == row["digit"])
            totals = counts[row["speaker"]]
            totals[0] += a
            totals[1] += b
            totals[2] += 1
            scores.append(b - a)
    return counts, np.array(scores)


def adaptation_counts():
    data = json.loads((ROOT / "whisper-adaptation.json").read_text(encoding="utf-8"))
    report(data)  # Recompute edit distances and check split membership before pairing.
    before = {r["file"]: r for r in data["tests"]["0"]["other_held"]}
    counts = defaultdict(lambda: [0, 0, 0])
    for row in data["tests"][str(data["selected"])]["other_held"]:
        old = before[row["file"]]
        speaker = row["file"].split("_")[1]
        totals = counts[speaker]
        totals[0] += old["edits"]
        totals[1] += row["edits"]
        totals[2] += old["chars"]
    return counts


def speaker_distribution(counts):
    groups = np.array([counts[speaker] for speaker in sorted(counts)])
    # At most six distinct speakers in these panels. Enumerate ordered samples.
    picks = np.array(list(product(range(len(groups)), repeat=len(groups))))
    a, b, n = groups[picks].sum(axis=1).T
    return 100 * (b - a) / n


def recording_distribution(scores):
    # Each draw adds -1, 0 or +1. Convolution accumulates the sum distribution.
    n = len(scores)
    step = np.bincount(scores + 1, minlength=3) / n
    probability = np.array([1.0])
    for _ in range(n):
        probability = np.convolve(probability, step)
    return np.arange(-n, n + 1) * 100 / n, probability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    digits, scores = digit_counts()
    support, probabilities = recording_distribution(scores)
    bounds = support[np.searchsorted(np.cumsum(probabilities), [.025, .975])]
    print("recording draws, accuracy change (percentage points)", bounds)
    for title, counts in (("Digit correct", digits), ("Whisper edits", adaptation_counts())):
        dist = speaker_distribution(counts)
        pooled = np.sum(list(counts.values()), axis=0)
        print(title, "before, after, denominator")
        for speaker in sorted(counts):
            print(speaker, *counts[speaker])
        print("observed", 100 * (pooled[1] - pooled[0]) / pooled[2],
              "speaker draws", len(dist), "percentiles",
              np.quantile(dist, [.025, .975], method="inverted_cdf"))
    if args.figure:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(7.2, 3.5), layout="constrained")
        ax = fig.subplots()
        values, freq = np.unique(speaker_distribution(digits), return_counts=True)
        keep = probabilities > 0.0001
        ax.plot(support[keep], np.cumsum(probabilities)[keep], drawstyle="steps-post",
                label="Draw 180 recordings", color="#166186")
        ax.step(values, np.cumsum(freq) / freq.sum(), where="post",
                label="Draw 6 speakers", color="#99461c")
        for q in (.025, .975):
            ax.axhline(q, color="gray", ls=":", lw=.7)
        ax.set(xlabel="DTW minus straight alignment accuracy (percentage points)",
               ylabel="Cumulative probability", ylim=(-.03, 1.03))
        ax.legend(loc="center right")
        fig.savefig(args.figure, dpi=150)


if __name__ == "__main__":
    main()
