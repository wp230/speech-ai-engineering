"""Extract a Seoul Corpus excerpt and display the researchers' aligned labels."""
import argparse
import json
from math import isfinite, nextafter
from pathlib import Path

import parselmouth
from parselmouth.praat import call
import soundfile as sf


def interval(grid, tier, i):
    return (call(grid, "Get start time of interval", tier, i),
            call(grid, "Get end time of interval", tier, i),
            call(grid, "Get label of interval", tier, i))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flac", type=Path, help="Original recording next to its .TextGrid")
    parser.add_argument("output", type=Path, help="New excerpt WAV file")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--word-at", type=float, metavar="SECONDS")
    group.add_argument("--utterance-at", type=float, metavar="SECONDS")
    group.add_argument("--span", nargs=2, type=float, metavar=("START", "END"))
    args = parser.parse_args()
    grid = parselmouth.read(str(args.flac.with_suffix(".TextGrid")))
    tiers = {1: "phoneme", 2: "pWord.prono.", 4: "utt.prono.", 5: "pWord.ortho.", 7: "utt.ortho."}
    if any(call(grid, "Get tier name", i) != name for i, name in tiers.items()):
        parser.error("The TextGrid tiers must follow the original Seoul Corpus order")
    with sf.SoundFile(args.flac) as audio:
        rate, duration = audio.samplerate, len(audio) / audio.samplerate
        if abs(round(grid.xmax * rate) - len(audio)) > 1:
            parser.error("TextGrid and recording durations differ")
        if args.span is None:
            tier, t = (5, args.word_at) if args.word_at is not None else (7, args.utterance_at)
            if not 0 <= t < min(duration, grid.xmax):
                parser.error("Time must be within the recording")
            start, end, _ = interval(grid, tier, call(grid, "Get interval at time", tier, t))
            end = min(end, duration)
        else:
            start, end = args.span
        if not (isfinite(start) and isfinite(end) and 0 <= start < end <= min(duration, grid.xmax)):
            parser.error("Span must lie within the recording")
        first, last = round(start * rate), round(end * rate)
        if last <= first:
            parser.error("Empty excerpt at the sampling resolution")
        audio.seek(first)
        samples = audio.read(last - first, dtype="int32", always_2d=True)
        subtype = audio.subtype

    labels = {}
    for i, name in tiers.items():
        first_label = int(call(grid, "Get interval at time", i, start))
        last_label = int(call(grid, "Get interval at time", i, nextafter(end, start)))
        rows = [interval(grid, i, n) for n in range(first_label, last_label + 1)]
        labels[name] = [row for row in rows if row[1] > start and row[0] < end]

    with args.output.open("xb") as dest:
        sf.write(dest, samples, rate, format="WAV", subtype=subtype)
    print(json.dumps({"recording": args.flac.name, "sample_rate": rate,
                      "start_sample": first, "stop_sample": last,
                      "source_intervals_seconds": labels}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
