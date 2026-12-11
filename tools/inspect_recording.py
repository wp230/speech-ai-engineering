"""Run the book's PCM and log-Mel experiments on a reader's local WAV."""
import argparse
import json
import os
import re
import wave
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from recording_gaps import zero_runs


def run_chapter(name):
    path = Path(__file__).resolve().parents[1] / "manuscript" / name
    cells = re.findall(r"^```\{\.python \.input\}\n(.*?)^```$", path.read_text(encoding="utf-8"), re.M | re.S)
    if not cells:
        raise ValueError(f"No executable cells found in {name}")
    namespace = {}
    for cell in cells:
        exec(compile(cell, str(path), "exec"), namespace)
    return namespace


def plot_selection(samples, features, record, hop, output):
    rate = record["sample_rate"]
    start, stop = record["start_seconds"], record["stop_seconds"]
    centers = (np.arange(features.shape[1])*hop + (stop-start)*rate/2) / rate
    half_step = hop/(2*rate)
    fig = Figure(figsize=(8, 5.8), layout="constrained")
    wave_ax, mel_ax = fig.subplots(2, 1, sharex=True)
    wave_ax.plot(np.arange(len(samples))/rate, samples, linewidth=.6, color="#174f76")
    wave_ax.axvspan(start, stop, color="#c84c19", alpha=.55,
                    label=f"Frame {record['frame']}: {start:.3f} to {stop:.3f} s")
    wave_ax.set(ylabel="PCM amplitude", xlim=(0, len(samples)/rate))
    wave_ax.legend(loc="upper right")
    picture = mel_ax.imshow(features, origin="lower", aspect="auto", interpolation="nearest",
                            extent=(centers[0]-half_step, centers[-1]+half_step,
                                    -.5, features.shape[0]-.5), cmap="magma")
    mel_ax.axvline((start+stop)/2, color="white", linestyle="--", linewidth=1)
    mel_ax.set(xlabel="Time (s)", ylabel="Mel band index")
    fig.colorbar(picture, ax=[wave_ax, mel_ax], label="Natural log of band energy",
                 shrink=.75)
    fig.savefig(output, dpi=140)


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
                  start_seconds=start/fs, stop_seconds=(start+width)/fs, mel_shape=mel["features"].shape,
                  zero_runs_20ms=zero_runs(pcm["samples"], (fs + 49) // 50))
    with wave.open(str(args.wav), "rb") as src:
        src.setpos(start)
        frame = src.readframes(width)
    args.output.mkdir(parents=True, exist_ok=False)
    with wave.open(str(args.output / "frame.wav"), "wb") as out:
        out.setparams((1, 2, fs, width, "NONE", "not compressed"))
        out.writeframes(frame)
    np.save(args.output / "log-mel.npy", mel["features"])
    plot_selection(pcm["samples"], mel["features"], record, hop, args.output / "frame-map.png")
    report = json.dumps(record, ensure_ascii=False, indent=2)
    (args.output / "frame.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
