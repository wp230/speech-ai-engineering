"""Run the book's PCM and log-Mel experiments on a reader's local WAV."""
import argparse
import json
import os
import re
import wave
from pathlib import Path

import numpy as np


def run_chapter(name):
    path = Path(__file__).resolve().parents[1] / "manuscript" / name
    cells = re.findall(r"^```\{\.python \.input\}\n(.*?)^```$", path.read_text(encoding="utf-8"), re.M | re.S)
    if not cells:
        raise ValueError(f"No executable cells found in {name}")
    namespace = {}
    for cell in cells:
        exec(compile(cell, str(path), "exec"), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path, help="New directory for this analysis")
    parser.add_argument("--time", type=float, help="Select the frame starting at or just before this many seconds")
    args = parser.parse_args()
    os.environ["SPEECH_WAV"] = str(args.wav.resolve(strict=True))
    pcm = run_chapter("pcm.md")
    mel = run_chapter("mel.md")
    fs, hop, width = mel["fs"], mel["hop"], mel["width"]
    if args.time is not None and not 0 <= args.time < len(pcm["samples"]) / fs:
        parser.error("--time must lie within the recording")
    index = mel["k"] if args.time is None else int(args.time * fs // hop)
    if index >= mel["features"].shape[1]:
        parser.error("the selected frame crosses the unpadded end of the recording")
    start = index * hop
    record = dict(sample_rate=fs, frame=index, start_sample=start, stop_sample=start+width,
                  start_seconds=start/fs, stop_seconds=(start+width)/fs, mel_shape=mel["features"].shape)
    with wave.open(str(args.wav), "rb") as src:
        src.setpos(start)
        frame = src.readframes(width)
    args.output.mkdir(parents=True, exist_ok=False)
    with wave.open(str(args.output / "frame.wav"), "wb") as out:
        out.setparams((1, 2, fs, width, "NONE", "not compressed"))
        out.writeframes(frame)
    np.save(args.output / "log-mel.npy", mel["features"])
    report = json.dumps(record, ensure_ascii=False, indent=2)
    (args.output / "frame.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
