"""Recalculate SpeakFaster timing and text-entry contrasts from the authors' tables."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

DIGEST = "9f9b9d5772b83799e34c954646a4c79d99a271cab986e4ceacdf7a08e1b2c4f8"
EVENTS = ("Keystrokes", "LLM latencies", "KeywordAE actions", "FillMask actions", "Misc.")
CONDITIONS = ("AAC Baseline", "AAC SpeakFaster", "Non-AAC Baseline", "Non-AAC SpeakFaster")


def read_tables(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the published figure and table file at commit fb80a71")
    fields = re.split(r"^=== (\w+) ===\s*$", raw.decode().replace("\r\n", "\n"), flags=re.M)
    return {name: list(csv.DictReader(StringIO(text.strip())))
            for name, text in zip(fields[1::2], fields[2::2], strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    tables = read_tables(args.data)
    for suffix, task in (("a", "LP1"), ("c", "FP1")):
        for setting in (["False", "True"] if suffix == "a" else [None]):
            wpm = {row["condition"]: float(row["wpm_mean"])
                   for row in tables[f"figure_9_panel_{suffix}"] if row.get("is_unscripted") == setting}
            gain = wpm["SpeakFaster"] - wpm["Baseline"]
            print(task, "unscripted", setting, "WPM", round(wpm["Baseline"], 3),
                  round(wpm["SpeakFaster"], 3), "relative gain %", round(100 * gain / wpm["Baseline"], 2))
    seconds = {name: {} for name in CONDITIONS}
    for row in tables["figure_10_panel_b"]:
        seconds[row["condition"]][row["event_type"]] = float(row["interval_millis"]) / 1000
    for name, pieces in seconds.items():
        print(name, "s/word", round(sum(pieces.values()), 4),
              "without server component", round(sum(pieces.values()) - pieces.get("LLM latencies", 0), 4))
    if args.figure:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(7.5, 3.8), layout="constrained")
        ax = fig.subplots()
        for i, name in enumerate(CONDITIONS):
            left = 0
            for event, color in zip(EVENTS, ("#305f82", "#d4a72c", "#b55634", "#398277", "#999999")):
                value = seconds[name].get(event, 0)
                ax.barh(i, value, left=left, color=color, label=event if i == 0 else None)
                left += value
        ax.set_yticks(range(4), ("LP1 baseline", "LP1 SpeakFaster", "Mobile baseline", "Mobile SpeakFaster"))
        ax.invert_yaxis()
        ax.set_xlabel("Time per word in scripted entry (seconds)")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=8)
        fig.savefig(args.figure, dpi=150)


if __name__ == "__main__":
    main()
