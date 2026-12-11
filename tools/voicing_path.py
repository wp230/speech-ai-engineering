"""Audit offline and fixed-lag voicing decisions on the same microphone frames."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from ptdb_pitch import CASES, MANIFEST, asset
from track_recording import track


def decode(evidence, cost, lags):
    """State 0 is unvoiced and state 1 is voiced. Ties prefer state 0."""
    count = len(evidence)
    parents = np.zeros((count, 2), dtype=np.int8)
    previous = np.zeros(2)
    live = {lag: np.zeros(count, dtype=bool) for lag in lags}
    for t, gain in enumerate(evidence):
        parents[t, 0] = int(previous[1] - cost > previous[0])
        parents[t, 1] = int(previous[1] > previous[0] - cost)
        previous = np.array([max(previous[0], previous[1] - cost),
                             max(previous[1], previous[0] - cost) + gain])
        winner = int(previous[1] > previous[0])
        for lag, decisions in live.items():
            if t >= lag:
                state = winner
                for j in range(t, t-lag, -1):
                    state = parents[j, state]
                decisions[t-lag] = state

    state = int(previous[1] > previous[0])
    offline = np.zeros(count, dtype=bool)
    for t in reversed(range(count)):
        offline[t] = state
        state = parents[t, state]
    # End of stream flushes the pending suffix with all available evidence.
    for lag, decisions in live.items():
        if lag:
            decisions[-lag:] = offline[-lag:]
    return offline, live


def analyze(mic, ref, cost, lags):
    rows = np.array(list(track(mic)))
    hz = rows[:, 3]
    gain = np.where(hz > 0, rows[:, 2] - .70, -np.inf)
    offline, live = decode(gain, cost, lags)
    indices = rows[:, 0].astype(int)
    take = (indices >= 2) & (indices < len(ref))
    indices = indices[take]
    truth = ref[indices]
    voiced = truth > 0
    for mode, path in [("offline", offline), *[(str(k), v) for k, v in live.items()]]:
        predicted = path[take]
        paired = voiced & predicted
        delta = indices[predicted != offline[take]]
        yield dict(mode=mode, frames=len(truth), changes=int(sum(predicted[1:] != predicted[:-1])),
                   false_voiced=int(sum(predicted & ~voiced)), missed=int(sum(voiced & ~predicted)),
                   gross=int(sum(np.abs(hz[take][paired] / truth[paired] - 1) > .20)),
                   differs_from_offline=len(delta), first_difference=int(delta[0]) if len(delta) else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cost", type=float, default=.30)
    args = parser.parse_args()
    if not np.isfinite(args.cost) or args.cost < 0:
        parser.error("Use a finite nonnegative transition cost")
    args.folder.mkdir(parents=True, exist_ok=True)
    hashes = {name: digest for digest, name in (s.split() for s in MANIFEST.read_text().splitlines())}
    writer = None
    for case in args.case or CASES:
        mic = asset(args.folder, f"mic_{case}.wav", hashes, args.fetch)
        ref = asset(args.folder, f"ref_{case}.f0", hashes, args.fetch)
        for result in analyze(mic, np.loadtxt(ref)[:, 0], args.cost, (0, 1, 3, 5)):
            row = dict(file=case, switch_cost=args.cost, **result)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
