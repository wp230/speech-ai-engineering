"""Compare vowel snapshots and time courses using measurements supplied by Hillenbrand et al."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pitch_candidates import ARCHIVE_SHA, records


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Use the original h95-alldata.zip from chapter 2")
    names, curves, skipped = [], [], []
    with ZipFile(path) as z:
        for row in records(z, "vowdata.dat"):
            curve = np.array([[int(row[j]), int(row[j + 1])] for j in (7, 10, 13)])
            if (curve <= 0).any():
                skipped.append(row[0])
            else:
                names.append(row[0])
                curves.append(curve)
    return np.array(names), np.array(curves), skipped


def classify(x, labels, test):
    train = x[~test]
    scale = train.std(axis=0)
    mean = train.mean(axis=0)
    z = (x - mean) / scale
    classes = np.unique(labels[~test])
    centers = np.stack([z[(labels == label) & ~test].mean(axis=0) for label in classes])
    squared = ((z[test, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return classes[squared.argmin(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    names, curves, skipped = load(args.archive)
    labels = np.array([name[3:] for name in names])
    test = np.array([int(name[1:3]) % 5 == 0 for name in names])
    mid = curves[:, 1, :]
    ends = curves[:, 2, :] - curves[:, 0, :]
    moved = np.column_stack([mid, ends])
    reps = {
        "middle": mid,
        "change": ends,
        "middle_and_change": moved,
        "three_positions": curves.reshape(len(names), 6),
    }
    predicted = {key: classify(x, labels, test) for key, x in reps.items()}
    print("skipped", len(skipped), skipped[:6], "train/test", sum(~test), sum(test))
    truth = labels[test]
    for key, pred in predicted.items():
        print(key, "correct", sum(pred == truth), "/", len(truth))
    a = predicted["middle"] == truth
    b = predicted["middle_and_change"] == truth
    for old, new in [(1, 1), (0, 1), (1, 0), (0, 0)]:
        sel = (a == old) & (b == new)
        print("correct before/after", old, new, sum(sel), names[test][sel][:4].tolist())
    for label in np.unique(labels):
        sub = labels == label
        print(
            label,
            "n",
            sum(sub),
            "median delta F1,F2",
            np.median(ends[sub], axis=0).tolist(),
            "test middle/with change/total",
            sum(a & (truth == label)),
            sum(b & (truth == label)),
            sum(truth == label),
        )
    for name in ("m01ae", "m01ei", "m01iy", "m01oa"):
        print(name, curves[names == name][0].tolist())
    if args.figure:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(7.5, 3.6), layout="constrained")
        axes = fig.subplots(1, 2)
        for name in ("m01ae", "m01ei", "m01iy", "m01oa"):
            for j, ax in enumerate(axes):
                ax.plot(
                    [20, 50, 80], curves[names == name][0, :, j], marker="o", label=name
                )
                ax.set(
                    xticks=[20, 50, 80],
                    xlabel="Position in vowel (%)",
                    ylabel=f"F{j + 1} (Hz)",
                )
        axes[0].legend(fontsize=8, ncol=2)
        with args.figure.open("xb") as out:
            fig.savefig(out, format="png", dpi=170)


if __name__ == "__main__":
    main()
