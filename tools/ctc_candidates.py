"""Score complete transcripts on a saved subset of normalized CTC log probabilities."""
import argparse
import json
from pathlib import Path

import numpy as np


def log_probability(logp, tokens, blank):
    states = np.full(2 * len(tokens) + 1, blank, dtype=int)
    states[1::2] = tokens
    previous = np.full(len(states), -np.inf)
    previous[0] = 0.
    skip = (states[2:] != blank) & (states[2:] != states[:-2])
    for frame in logp:
        current = previous.copy()
        current[1:] = np.logaddexp(current[1:], previous[:-1])
        current[2:] = np.logaddexp(current[2:], np.where(skip, previous[:-2], -np.inf))
        previous = current + frame[states]
    return float(np.logaddexp.reduce(previous[-2:]))


def evaluate(data):
    ids = data["ids"]
    blank = ids.index(data["blank_id"])
    logp = np.array(data["log_probs"], dtype=float)
    candidates = data["candidates"]
    tokens = [[ids.index(i) for i in row["ids"]] for row in candidates]
    scores = [log_probability(logp, target, blank) for target in tokens]
    if not np.isfinite(scores).all():
        raise ValueError("At least one candidate has no valid path in the recording")
    return logp, blank, tokens, scores


def swap_frames(logp, blank, targets, columns):
    margins = []
    for t in range(len(logp)):
        changed = logp.copy()
        changed[t, columns] = logp[t, columns[::-1]]
        a, b = [log_probability(changed, target, blank) for target in targets]
        margins.append(a - b)
    return np.array(margins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--swap-ids", type=int, nargs=2, metavar=("A", "B"),
                        help="Swap two emission columns at one frame; compare the first two candidates")
    args = parser.parse_args()
    data = json.loads(args.trace.read_text(encoding="utf-8"))
    logp, blank, tokens, scores = evaluate(data)
    for row, score in zip(data["candidates"], scores):
        print(f"{score:10.5f}  {row['text']}")
    if args.swap_ids:
        if len(tokens) < 2 or any(i not in data["ids"] for i in args.swap_ids):
            parser.error("Two candidates and two IDs retained in the trace are required")
        columns = [data["ids"].index(i) for i in args.swap_ids]
        margins = swap_frames(logp, blank, tokens[:2], columns)
        baseline = scores[0] - scores[1]
        print(f"initial log margin A-B: {baseline:.5f}")
        for t in np.argsort(-abs(margins-baseline), kind="stable")[:5]:
            print(f"frame {t:3d}  margin {margins[t]:9.5f}  change {margins[t]-baseline:+9.5f}")


if __name__ == "__main__":
    main()
