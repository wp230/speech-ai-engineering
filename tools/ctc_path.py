"""Best CTC alignment for a non-empty label sequence, using log scores."""
import numpy as np


def best_path(logp, labels, blank):
    frames, vocab = logp.shape
    if not labels or not frames or not 0 <= blank < vocab:
        raise ValueError("Need frames, labels, and a valid blank")
    if any(token == blank or not 0 <= token < vocab for token in labels):
        raise ValueError("Target contains blank or out-of-range token")
    states = [blank]
    for token in labels:
        states.extend([token, blank])
    previous = np.full(len(states), -np.inf)
    previous[0] = 0.
    parents = np.zeros((frames, len(states)), dtype=np.int8)
    for t in range(frames):
        current = np.full_like(previous, -np.inf)
        for j, token in enumerate(states):
            candidates = [previous[j]]
            if j >= 1:
                candidates.append(previous[j-1])
            if j >= 2 and token != blank and token != states[j-2]:
                candidates.append(previous[j-2])
            delta = int(np.argmax(candidates))
            parents[t, j] = delta
            current[j] = candidates[delta] + logp[t, token]
        previous = current
    j = len(states) - 2 + int(np.argmax(previous[-2:]))
    if not np.isfinite(previous[j]):
        raise ValueError("No CTC path can produce this target")
    path = np.empty(frames, dtype=int)
    for t in reversed(range(frames)):
        path[t] = j
        j -= parents[t, j]
    return path
