"""Plot the Korean candidate contrast on the original sample grid and two CTC grids."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from matplotlib.figure import Figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("muted", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    traces = [json.loads(p.read_text(encoding="utf-8")) for p in (args.original, args.muted)]
    digest = hashlib.sha256(args.wav.read_bytes()).hexdigest()
    if any(t["wav_sha256"] != digest for t in traces):
        parser.error("WAV and trace source hashes must match")
    clean, muted = traces
    if clean["mute_samples"] is not None or muted["mute_samples"] != [6400, 6800]:
        parser.error("Use the chapter 13 original and [6400, 6800) traces")
    signal, rate = sf.read(args.wav)
    fig = Figure(figsize=(7.0, 4.6), layout="constrained")
    waveform, before, after = fig.subplots(3, 1, sharex=True, height_ratios=(1.2, 1, 1))
    waveform.plot(1000*np.arange(len(signal))/rate, signal, linewidth=.55, color="#234c73")
    waveform.axvspan(400,425, color="#e38d39", alpha=.4)
    waveform.set(ylabel="Amplitude", title="Original waveform and the 25 ms input edit")
    for ax, data, title in zip((before, after), traces, ("Original CTC output", "CTC output after input edit")):
        cols = [data["ids"].index(i) for i in (261, 905, data["blank_id"])]
        values = np.exp(np.array(data["log_probs"])[:, cols])
        stride, width = data["frame_stride"], data["frame_width"]
        centers = (np.arange(len(values))*stride + (width-1)/2) * 1000 / data["rate"]
        halfstep = 500 * stride / data["rate"]
        heat = ax.imshow(values.T, aspect="auto", interpolation="nearest", origin="lower",
                         extent=(centers[0]-halfstep, centers[-1]+halfstep, -.5, 2.5),
                         vmin=0, vmax=1, cmap="Blues")
        ax.set(yticks=[0, 1, 2], yticklabels=["go", "gol", "blank"], title=title)
    after.set(xlabel="Time from start of excerpt (ms)", xlim=(310, 525))
    fig.colorbar(heat, ax=[before, after], label="Probability", shrink=.9)
    with args.output.open("xb") as out:
        fig.savefig(out, format="png", dpi=170)


if __name__ == "__main__":
    main()
