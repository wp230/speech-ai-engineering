"""Measure speaking and articulation rates from a reader's recorded interval annotations."""
import argparse
import json
from math import isfinite
from pathlib import Path

import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--span", nargs=2, type=float, metavar=("START", "END"), required=True)
    parser.add_argument("--pause", nargs=2, type=float, metavar=("START", "END"), action="append", default=[])
    parser.add_argument("--syllables", type=int, required=True, help="Count from a reviewed pronunciation transcript")
    parser.add_argument("--listener-transcript", help="Optional separate record of what another listener understood")
    args = parser.parse_args()
    info = sf.info(args.recording)

    def sample(t):
        if not isfinite(t) or not 0 <= t <= info.duration:
            parser.error("Times must be finite and within the recording")
        return round(t * info.samplerate)

    begin, end = map(sample, args.span)
    if begin >= end or args.syllables < 1:
        parser.error("Use a nonempty speech span with a positive syllable count")
    pauses = sorted(tuple(map(sample, pair)) for pair in args.pause)
    previous = begin
    for left, right in pauses:
        if not begin < left < right < end or left < previous:
            parser.error("Pauses must be inside the speech span and must not overlap")
        previous = right
    elapsed = end - begin
    pause_samples = sum(right - left for left, right in pauses)
    speaking_time = elapsed / info.samplerate
    articulation_time = (elapsed - pause_samples) / info.samplerate
    print(json.dumps({"recording": args.recording.name, "sample_rate": info.samplerate,
                      "span_samples": [begin, end], "pause_samples": pauses, "syllables": args.syllables,
                      "speaking_seconds": speaking_time, "articulation_seconds": articulation_time,
                      "speaking_syllables_per_second": args.syllables / speaking_time,
                      "articulation_syllables_per_second": args.syllables / articulation_time,
                      "listener_transcript": args.listener_transcript}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
