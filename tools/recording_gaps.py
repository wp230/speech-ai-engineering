"""Compare masking and deletion of a known interval in a short mono PCM16 WAV."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import wave

import numpy as np


def zero_runs(codes, minimum_samples):
    """Return half-open intervals of consecutive zero codes."""
    zero = codes == 0
    edges = np.flatnonzero(np.diff(zero, prepend=False, append=False))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= minimum_samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the two variants")
    parser.add_argument("--span", nargs=2, required=True, type=float, metavar=("START", "STOP"),
                        help="Times in seconds on the input recording")
    args = parser.parse_args()
    with wave.open(str(args.wav), "rb") as stream:
        rate = stream.getframerate()
        count = stream.getnframes()
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2 or not 0 < count <= 30 * rate:
            parser.error("Use a mono PCM16 WAV up to 30 seconds long")
        raw = stream.readframes(count)
    if len(raw) != 2 * count:
        parser.error("The file ended before the advertised number of samples")
    samples = np.frombuffer(raw, dtype="<i2")
    start, stop = args.span
    if not all(map(isfinite, args.span)) or not 0 <= start < stop <= count / rate:
        parser.error("--span must lie inside the recording")
    first, last = round(start * rate), round(stop * rate)
    if last <= first or last - first == count:
        parser.error("Select at least one sample and leave some of the recording")
    muted = samples.copy()
    muted[first:last] = 0
    cut = np.concatenate((samples[:first], samples[last:]))
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"rate": rate, "source_sha256": sha256(args.wav.read_bytes()).hexdigest(),
              "source_interval": [first, last], "variants": {}}
    for name, codes in (("source", samples), ("muted", muted), ("cut", cut)):
        if name != "source":
            with wave.open(str(args.output / f"{name}.wav"), "wb") as out:
                out.setparams((1, 2, rate, len(codes), "NONE", "not compressed"))
                out.writeframes(codes.astype("<i2", copy=False).tobytes())
        report["variants"][name] = {"samples": len(codes),
                                    "zero_runs_20ms": zero_runs(codes, (rate + 49) // 50)}
    result = json.dumps(report, indent=2)
    (args.output / "gaps.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
