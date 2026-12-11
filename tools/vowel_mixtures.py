"""Fit vowel-conditional Gaussian mixtures to published F1 and F2 measurements."""
import argparse
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp

from pitch_candidates import ARCHIVE_SHA

VOWELS = ("iy", "ih", "eh", "ae")


def load_measurements(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Use the Hillenbrand archive version cited in chapter 2")
    with ZipFile(path) as archive:
        lines = archive.read("vowdata.dat").decode("ascii", errors="replace").splitlines()
    names, features = [], []
    for line in lines:
        fields = line.split()
        if not fields or not re.fullmatch(r"[mwbg][0-9]{2}[a-z]{2}", fields[0]):
            continue
        if fields[0][3:] not in VOWELS:
            continue
        pair = [int(value) for value in fields[3:5]]
        if min(pair) > 0:
            names.append(fields[0])
            features.append(pair)
    return np.array(names), np.array(features, dtype=float)


def log_components(x, weights, means, variances):
    squared = (x[:, None, :] - means)**2
    norm = np.log(2 * np.pi * variances)
    return np.log(weights) - .5 * (norm + squared / variances).sum(axis=2)


def fit(x, count):
    # Start at evenly spaced ranks of the first formant; estimate all parameters by EM.
    ordered = x[np.argsort(x[:, 0], kind="stable")]
    ranks = ((np.arange(count) + .5) * len(x) / count).astype(int)
    means = ordered[ranks]
    weights = np.full(count, 1. / count)
    variances = np.tile(np.maximum(x.var(axis=0), 1.), (count, 1))
    for _ in range(60):
        log_joint = log_components(x, weights, means, variances)
        responsibility = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
        mass = responsibility.sum(axis=0)
        weights = mass / len(x)
        means = responsibility.T @ x / mass[:, None]
        offsets = x[:, None, :] - means
        variances = np.maximum((responsibility[:, :, None] * offsets**2).sum(axis=0) / mass[:, None], 1.)
    return weights, means, variances


def plot_formants(path, x, labels, test, prediction):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.2, 3.4), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    markers = ("o", "^", "s", "D")
    for ax, selected, title in zip(axes, (~test, test), ("Training speakers", "Held-out speakers")):
        for i, vowel in enumerate(VOWELS):
            points = x[(labels == i) & selected]
            ax.scatter(points[:, 0], points[:, 1], s=13, alpha=.65, marker=markers[i], label=vowel)
        ax.set(xlabel="F1 (Hz)", title=title)
    errors = x[test][prediction != labels[test]]
    axes[1].scatter(errors[:, 0], errors[:, 1], facecolors="none", edgecolors="black",
                    linewidths=.8, s=55, label="Error")
    axes[0].set_ylabel("F2 (Hz)")
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].legend(handles=axes[1].collections[-1:], fontsize=8)
    with path.open("xb") as output:
        fig.savefig(output, dpi=180, format="png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--figure", type=Path, help="Save a new F1/F2 plot as PNG")
    args = parser.parse_args()
    names, x = load_measurements(args.archive)
    labels = np.array([VOWELS.index(name[3:]) for name in names])
    test = np.array([int(name[1:3]) % 5 == 0 for name in names])
    print("train/test files", int((~test).sum()), int(test.sum()), "speakers",
          len({n[:3] for n in names[~test]}), len({n[:3] for n in names[test]}))
    for dims in (1, 2):
        for count in (1, 2):
            columns = []
            for i in range(len(VOWELS)):
                params = fit(x[(labels == i) & ~test, :dims], count)
                joint = log_components(x[test, :dims], *params)
                columns.append(logsumexp(joint, axis=1))
            scores = np.stack(columns, axis=1)
            prediction = scores.argmax(axis=1)
            confusion = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
            np.add.at(confusion, (labels[test], prediction), 1)
            print(f"features={dims} components={count} correct={confusion.trace()}/{confusion.sum()}")
            print(confusion)
            example = next(i for i, n in enumerate(names[test]) if n == "w05ih")
            print("w05ih", x[test][example], np.round(scores[example], 4))
            if dims == 2 and count == 2 and args.figure:
                plot_formants(args.figure, x, labels, test, prediction)


if __name__ == "__main__":
    main()
