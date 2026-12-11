"""Score the fixed FSDD verification protocol using only the Python standard library."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def error_counts(rows, threshold):
    misses = sum(target and score < threshold for target, score in rows)
    false_accepts = sum(not target and score >= threshold for target, score in rows)
    return misses, false_accepts


def select_threshold(development):
    targets = sum(target for target, _ in development)
    others = len(development) - targets

    def cost(threshold):
        misses, false_accepts = error_counts(development, threshold)
        return misses * others + false_accepts * targets, -threshold

    return min((i / 100 for i in range(50, 100, 5)), key=cost)


def read_trials(path):
    groups = defaultdict(list)
    enrollment = {}
    roles = {}
    observed = set()
    speakers = set()
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            trial, claim = row["trial"], row["claim"]
            digit, speaker, _ = trial.split("_")
            files = tuple(row["enroll_files"].split())
            size = len(files)
            role, channel = row["role"], row["channel"]
            expected_digit = {"develop": "5", "test-five": "5", "test-nine": "9"}
            if expected_digit.get(role) != digit or roles.setdefault(trial, role) != role:
                raise ValueError(f"Inconsistent evaluation split: {trial}")
            channels = ("original",) if role == "develop" else ("original", "bandpass")
            if channel not in channels or size not in (1, 3) or len(set(files)) != size:
                raise ValueError(f"Unexpected condition for {trial}")
            if any(name.split("_")[:2] != ["0", claim] for name in files):
                raise ValueError(f"Invalid enrollment for {claim}")
            if enrollment.setdefault((claim, size), files) != files:
                raise ValueError(f"Enrollment changed between trials for {claim}")
            score = float(row["score"])
            key = trial, claim, channel, size
            if key in observed or not -1.000001 <= score <= 1.000001:
                raise ValueError(f"Invalid score or repeated trial: {key}")
            observed.add(key)
            speakers.add(speaker)
            groups[size, role, channel].append((speaker == claim, score))
    if len(speakers) != 6 or {key[0] for key in enrollment} != speakers:
        raise ValueError("Expected the six FSDD speakers in both enrollment and evaluation")
    for speaker in speakers:
        if enrollment[speaker, 1] != enrollment[speaker, 3][:1]:
            raise ValueError(f"Enrollment conditions do not share the first recording: {speaker}")
        for role in ("develop", "test-five", "test-nine"):
            trials = [t for t, r in roles.items() if r == role and t.split("_")[1] == speaker]
            if len(trials) != 6:
                raise ValueError(f"Expected six probes for {speaker} in {role}")
    if len(observed) != 2160:
        raise ValueError("Incomplete set of paired original and filtered scores")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    groups = read_trials(parser.parse_args().scores)
    for size in (1, 3):
        threshold = select_threshold(groups[size, "develop", "original"])
        print(f"enroll={size} threshold={threshold:.2f}")
        for (n, role, channel), rows in groups.items():
            if n == size:
                targets = sum(target for target, _ in rows)
                misses, accepts = error_counts(rows, threshold)
                print(f"  {role:10} {channel:8} miss {misses}/{targets}  false accept {accepts}/{len(rows)-targets}")


if __name__ == "__main__":
    main()
