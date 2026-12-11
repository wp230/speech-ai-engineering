"""Recognize isolated FSDD digits with fixed and flexible frame alignments."""

import argparse
import csv
import wave
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import librosa
import numpy as np
from numba import njit
from scipy.fft import dct
from scipy.spatial.distance import cdist

FSDD_SHA = "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"


MEL_BANK = librosa.filters.mel(sr=8000, n_fft=200, n_mels=24, htk=True, norm=None)
WINDOW = np.hanning(200)


def frame_features(y):
    frames = np.lib.stride_tricks.sliding_window_view(y, 200)[::80]
    power = abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    logs = np.log(np.maximum(MEL_BANK @ power.T, 1e-8))
    return dct(logs, type=2, norm="ortho", axis=0)[1:13].T


def load_examples(path):
    if sha256(path.read_bytes()).hexdigest() != FSDD_SHA:
        raise ValueError("Use the original chapter 10 FSDD archive")
    examples = []
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            path = PurePosixPath(member)
            if path.parent.name != "recordings" or path.suffix != ".wav":
                continue
            digit, speaker, take = path.stem.split("_")
            if int(take) not in (0, 47, 48, 49):
                continue
            with wave.open(BytesIO(archive.read(member))) as src:
                if (src.getframerate(), src.getsampwidth(), src.getnchannels()) != (
                    8000,
                    2,
                    1,
                ):
                    raise ValueError(path.name)
                y = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2") / 32768
            features = frame_features(y)
            examples.append((path.stem, int(digit), speaker, int(take), features))
    return examples


def straight_path(n, m):
    length = max(n, m)
    if length == 1:
        return np.array([[0, 0]])
    step = np.arange(length)

    def indices(count):
        return (2 * step * (count - 1) + length - 1) // (2 * (length - 1))

    return np.column_stack((indices(n), indices(m)))


def path_score(cost, path):
    weights = np.r_[2, np.diff(path, axis=0).sum(axis=1)]
    return np.dot(weights, cost[tuple(path.T)]) / sum(cost.shape)


@njit
def accumulate(cost):
    n, m = cost.shape
    totals = np.full((n + 1, m + 1), np.inf)
    totals[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = cost[i - 1, j - 1]
            totals[i, j] = min(
                totals[i - 1, j - 1] + 2 * c, totals[i - 1, j] + c, totals[i, j - 1] + c
            )
    return totals


def best_path(cost, totals):
    i, j = cost.shape
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        c = cost[i - 1, j - 1]
        which = np.argmin(
            (totals[i - 1, j - 1] + 2 * c, totals[i - 1, j] + c, totals[i, j - 1] + c)
        )
        if which != 2:
            i -= 1
        if which != 1:
            j -= 1
    return np.array(path[::-1])


def figure(path, examples, row):
    from matplotlib.figure import Figure

    data = {name: features for name, _, _, _, features in examples}
    query = row["query"]
    fig = Figure(figsize=(7.8, 3.65), layout="constrained")
    axes = fig.subplots(1, 2)
    pairs = []
    for key in ("straight_template", "dtw_template"):
        name = row[key]
        cost = cdist(data[query], data[name])
        pairs.append((name, cost))
    limit = max(c.max() for _, c in pairs)
    for ax, (name, cost) in zip(axes, pairs):
        im = ax.imshow(
            cost, origin="lower", aspect="auto", vmin=0, vmax=limit, cmap="cividis"
        )
        for p, fmt, label in [
            (straight_path(*cost.shape), "w--", "Fixed"),
            (best_path(cost, accumulate(cost)), "r-", "DTW"),
        ]:
            ax.plot(p[:, 1], p[:, 0], fmt, label=label, linewidth=1.6)
        ax.set(xlabel=f"Template frame: {name}", ylabel=f"Query frame: {query}")
        ax.legend(fontsize=8)
    fig.colorbar(im, ax=axes, label="Frame distance", shrink=0.85)
    with path.open("xb") as out:
        fig.savefig(out, format="png", dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--csv", type=Path, help="Write predictions to a new file")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--query", default="0_lucas_47")
    args = parser.parse_args()
    examples = load_examples(args.archive)
    templates = [e for e in examples if e[3] == 0]
    tests = [e for e in examples if e[3] != 0]
    rows = []
    for name, digit, speaker, take, query in tests:
        results = []
        for ref, target, voice, _, features in templates:
            if voice == speaker:
                continue
            cost = cdist(query, features)
            fixed = path_score(cost, straight_path(*cost.shape))
            dtw = accumulate(cost)[-1, -1] / sum(cost.shape)
            if dtw > fixed + 1e-9:
                raise AssertionError("The fixed path is feasible for DTW")
            results.append((ref, target, fixed, dtw))
        if len(results) != 50:
            raise ValueError(name)
        row = dict(query=name, speaker=speaker, digit=digit, frames=len(query))
        for col, method in [(2, "straight"), (3, "dtw")]:
            winner = min(results, key=lambda item: (item[col], item[0]))
            row[method + "_template"] = winner[0]
            row[method + "_digit"] = winner[1]
            row[method + "_distance"] = round(winner[col], 6)
        rows.append(row)
    for name in sorted({r["speaker"] for r in rows}):
        group = [r for r in rows if r["speaker"] == name]
        print(
            name,
            len(group),
            *[
                sum(r[key + "_digit"] == r["digit"] for r in group)
                for key in ("straight", "dtw")
            ],
        )
    counts = np.zeros((2, 2), dtype=int)
    for row in rows:
        counts[
            int(row["straight_digit"] == row["digit"]),
            int(row["dtw_digit"] == row["digit"]),
        ] += 1
    print("paired outcomes (wrong, correct)", counts.tolist())
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if args.figure:
        matches = [r for r in rows if r["query"] == args.query]
        if len(matches) != 1:
            parser.error("Choose a test file stem")
        figure(args.figure, examples, matches[0])


if __name__ == "__main__":
    main()
