"""Pair Seoul Korean stop measurements in S1 Data of PLOS ONE 15:e0240682."""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

SHA = "e1be53aba42ea03e1f451016487b45584fb33bf0d357ecb697c09dd2cb0d60cb"
TO_LENIS = str.maketrans({"타": "다", "탄": "단"})


def paired_rows(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected original S1 Data, pone.0240682.s002.ut8")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    groups = defaultdict(dict)
    for row in rows:
        word = row["TargetWord"].translate(TO_LENIS)
        key = (
            row["Age"],
            row["Speaker"],
            row["PhraseBoundary"],
            row["Focus"],
            word,
            row["Repetition"],
        )
        typ = row["C-type"]
        if typ in groups[key]:
            raise ValueError(f"Duplicate condition: {key}")
        groups[key][typ] = row
    paired = []
    for key, items in sorted(groups.items()):
        if len(items) != 2:
            continue
        a, b = items["Asp"], items["Len"]
        diff_ms = float(a["VOT"]) - float(b["VOT"])
        diff_st = 12 * np.log2(float(a["F0_Hz_25%point"]) / float(b["F0_Hz_25%point"]))
        paired.append((*key, diff_ms, diff_st))
    return rows, paired


def by_speaker(pairs):
    groups = defaultdict(list)
    for age, spk, bound, focus, _, _, dv, df in pairs:
        groups[(bound, focus, age, spk)].append((dv, df))
    return {k: np.median(v, axis=0) for k, v in groups.items()}


def draw(people, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.7, 5.6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for i, bound in enumerate(("IPi", "IPm")):
        for j, focus in enumerate(("Unf", "Fo")):
            ax = axes[i, j]
            ax.axvline(0, color="0.7", linewidth=0.8)
            ax.axhline(0, color="0.7", linewidth=0.8)
            for age, marker, color in [
                ("younger", "o", "#235a82"),
                ("older", "^", "#a94f16"),
            ]:
                vs = [v for k, v in people.items() if k[:3] == (bound, focus, age)]
                xy = np.array(vs)
                ax.scatter(
                    xy[:, 0],
                    xy[:, 1],
                    c=color,
                    marker=marker,
                    label=age,
                    s=19,
                    alpha=0.83,
                )
            ax.set_title(
                ("Phrase-initial" if i == 0 else "Phrase-medial")
                + ", "
                + ("no focus" if j == 0 else "focus"),
                fontsize=10,
            )
            if i == 1:
                ax.set_xlabel("VOT difference (ms)")
            if j == 0:
                ax.set_ylabel("Vowel F0 difference (semitones)")
    axes[0, 0].legend(fontsize=8)
    with path.open("xb") as output:
        fig.savefig(output, format="png", dpi=170)


def evaluate_threshold(rows):
    training = [
        r
        for r in rows
        if int(r["Speaker"][2:]) <= 6
        and r["PhraseBoundary"] == "IPm"
        and r["Focus"] == "Unf"
    ]
    values = np.array([float(r["VOT"]) for r in training])
    labels = np.array([r["C-type"] == "Asp" for r in training])
    centers = np.unique(values)
    candidates = np.r_[
        centers[0] - 1, (centers[1:] + centers[:-1]) / 2, centers[-1] + 1
    ]

    def balanced_score(cut):
        guessed = values >= cut
        return (guessed & labels).sum() * (~labels).sum() + (
            ~guessed & ~labels
        ).sum() * labels.sum()

    cut = max(candidates, key=balanced_score)
    print("training tokens", len(training), "threshold ms", cut)
    for bound in ("IPm", "IPi"):
        for focus in ("Unf", "Fo"):
            subset = [
                r
                for r in rows
                if int(r["Speaker"][2:]) > 6
                and r["PhraseBoundary"] == bound
                and r["Focus"] == focus
            ]
            matrix = np.zeros((2, 2), dtype=int)
            for r in subset:
                matrix[int(r["C-type"] == "Asp"), int(float(r["VOT"]) >= cut)] += 1
            print("test", bound, focus, "rows true Len,Asp", matrix.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    original, pairs = paired_rows(args.data)
    people = by_speaker(pairs)
    print(
        "tokens",
        len(original),
        "matched pairs",
        len(pairs),
        "unpaired tokens",
        len(original) - 2 * len(pairs),
    )
    for bd in ("IPi", "IPm"):
        for fc in ("Unf", "Fo"):
            for age in ("younger", "older"):
                sub = np.array([v for k, v in people.items() if k[:3] == (bd, fc, age)])
                n = sum((p[2], p[3], p[0]) == (bd, fc, age) for p in pairs)
                mid = np.median(sub, axis=0)
                print(
                    bd,
                    fc,
                    age,
                    "pairs",
                    n,
                    "people",
                    len(sub),
                    "median ms,st",
                    *mid.round(2),
                    "positive",
                    *(sub > 0).sum(axis=0),
                )
    evaluate_threshold(original)
    if args.figure:
        draw(people, args.figure)


if __name__ == "__main__":
    main()
