"""Measure the front end of the offline Zipformer used in chapter 14."""
import argparse
from math import gcd
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_16k(path):
    with sf.SoundFile(path) as src:
        if src.channels != 1 or not .16 <= len(src) / src.samplerate <= 15:
            raise ValueError("Use a mono utterance between 0.16 and 15 seconds")
        wave = src.read(dtype="float32")
        rate = src.samplerate
    if not np.isfinite(wave).all():
        raise ValueError("Nonfinite input")
    factor = gcd(rate, 16000)
    return resample_poly(wave, 16000 // factor, rate // factor)


def filterbank(wave):
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(16000, wave.tolist())
    bank.input_finished()
    return np.stack([bank.get_frame(t) for t in range(bank.num_frames_ready)])



def manual_filterbank(wave, preemphasis=.97):
    # Window t has nominal center 80 + 160*t and width 400.
    count = (len(wave) + 80) // 160
    padded = np.pad(wave.astype(np.float64), (120, 280), mode="symmetric")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:count]
    centered = frames - frames.mean(axis=1, keepdims=True)
    emphasized = centered - preemphasis * np.column_stack((centered[:, 0], centered[:, :-1]))
    power = abs(np.fft.rfft(emphasized * np.hanning(400)**.85, n=512))**2
    bins = 1127 * np.log1p(np.fft.rfftfreq(512, 1/16000) / 700)
    edges = np.linspace(1127*np.log1p(20/700), 1127*np.log1p(7600/700), 82)
    filters = []
    for left, center, right in zip(edges, edges[1:], edges[2:]):
        filters.append(np.maximum(0, np.minimum((bins-left)/(center-left), (right-bins)/(right-center))))
    return np.log(np.maximum(power @ np.array(filters).T, np.finfo(np.float32).eps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    wave = read_16k(args.wav)
    reference = filterbank(wave)
    if not 0 <= args.frame < len(reference):
        parser.error("Choose a frame inside the recording")
    measured = manual_filterbank(wave)
    without = manual_filterbank(wave, preemphasis=0)
    error = np.abs(measured - reference)
    log_floor = np.log(np.float32(np.finfo(np.float32).eps))
    print("samples, frames, bands", len(wave), *reference.shape)
    print("max, mean absolute error", error.max(), error.mean())
    print("floor cells", np.count_nonzero(reference == log_floor))
    t = args.frame
    print("frame", t, "raw extent", 160*t-120, 160*t+280)
    for band in (0, 10, 40, 79):
        print("band, reference, without preemphasis", band, round(float(reference[t,band]), 6),
              round(without[t, band], 6))
    if args.figure:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(7.4, 3.1), layout="constrained")
        ax = fig.subplots()
        ax.plot(reference[t], label="Native filterbank", color="#155a78")
        ax.plot(measured[t], ls="none", marker=".", markevery=3, label="NumPy", color="#262626")
        ax.plot(without[t], ls="--", label="Without preemphasis", color="#aa4d20")
        ax.set(xlabel="Mel band", ylabel="Natural log of energy", title=f"Frame {t} of {len(reference)}")
        ax.legend()
        fig.savefig(args.figure, dpi=150)


if __name__ == "__main__":
    main()
