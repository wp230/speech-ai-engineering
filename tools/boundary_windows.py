"""Reproduce the chapter 6 STFT comparison on the Seoul Corpus 'sagol' excerpt."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from matplotlib.figure import Figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpt", type=Path, help="gukmul-context.wav from chapter 3")
    parser.add_argument("figure", type=Path, help="New PNG file")
    args = parser.parse_args()
    wave, rate = sf.read(args.excerpt)
    if rate != 22050 or wave.shape != (37302,):
        parser.error("Use the 37,302-sample mono Seoul excerpt from chapter 3.")
    boundary = round(384.87318733491 * rate) - 8479465
    fig = Figure(figsize=(7.2, 4.8), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    for duration, ax in zip((10, 50), axes):
        width = round(rate * duration / 1000)
        hop = round(rate * .005)
        windows = np.lib.stride_tricks.sliding_window_view(wave, width)[::hop]
        starts = np.arange(len(windows)) * hop
        center = (starts + (width - 1) / 2) / rate
        window = np.hanning(width)
        spectrum = np.fft.rfft(windows * window, n=2048, axis=1)
        magnitude = 2 * np.abs(spectrum) / window.sum()
        magnitude[:, [0, -1]] *= .5
        level = 20 * np.log10(np.maximum(magnitude, 1e-6))
        hz = np.fft.rfftfreq(2048, 1 / rate)
        region = (.19 <= center) & (center <= .40)
        image = ax.pcolormesh(1000*center[region], hz/1000, level[region].T,
                              shading="nearest", vmin=-90, vmax=-20, cmap="magma")
        ax.axvline(1000*boundary/rate, color="cyan", linestyle="--")
        ax.set(ylabel="Frequency (kHz)", ylim=(0, 8), title=f"{duration} ms window")
    axes[1].set_xlabel("Time in excerpt (ms)")
    fig.colorbar(image, ax=axes, label="Amplitude (dB re 1)", shrink=.88)
    with args.figure.open("xb") as output:
        fig.savefig(output, dpi=155, format="png")


if __name__ == "__main__":
    main()
