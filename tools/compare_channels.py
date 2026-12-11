"""Estimate a sample offset and measure what channel averaging retains in voice recordings."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import welch
import soundfile as sf


def center(x):
    return x - x.mean()


def correlation_curve(first, second, limit):
    if limit < 1 or len(first) != len(second) or len(first) <= 2*limit+1:
        raise ValueError("Use equal-length channels with enough samples on both sides of the search")
    ref = center(first[limit:-limit])
    energy = np.sum(ref**2)
    lags = np.arange(-limit, limit+1)
    values = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        shifted = center(second[limit+lag:len(second)-limit+lag])
        denominator = np.sqrt(energy * np.sum(shifted**2))
        if denominator:
            values[i] = np.sum(ref * shifted) / denominator
    if not np.isfinite(values).any():
        raise ValueError("A constant channel gives no measurable offset")
    return lags, values


def retained_power(x, y, rate):
    n = min(1024, len(x))
    def spectrum(values):
        f, power = welch(values, fs=rate, window="hann", nperseg=n, noverlap=n//2)
        return f, power
    f, first = spectrum(x)
    _, second = spectrum(y)
    _, mixed = spectrum((x+y)/2)
    results = []
    for lo, hi in ((200,500),(500,1000),(1000,2000),(2000,4000),(4000,8000)):
        band = (f >= lo) & (f < hi)
        reference = ((first[band] + second[band])/2).sum()
        ratio = mixed[band].sum()/reference if reference else np.nan
        results.append((lo, hi, 10*np.log10(ratio) if ratio > 0 else (-np.inf if ratio == 0 else np.nan)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--enroll", type=Path, help="Compare four cropped signals with a chapter 21 WavLM enrollment")
    parser.add_argument("--span", nargs=2, type=float, metavar=("START_S","STOP_S"))
    parser.add_argument("--figure", type=Path, help="New PNG file for the offset curve and retained band power")
    args = parser.parse_args()
    first, rate = sf.read(args.first)
    second, other_rate = sf.read(args.second)
    if first.ndim != 1 or second.ndim != 1 or rate != other_rate or len(first) != len(second):
        parser.error("Use two mono files with matching sample counts and sample rates")
    if args.span:
        a, b = [round(s*rate) for s in args.span]
        if not 0 <= a < b <= len(first):
            parser.error("Span must be inside both recordings")
        first, second = first[a:b], second[a:b]
    limit = round(.002*rate)
    lags, correlations = correlation_curve(first, second, limit)
    i = int(np.nanargmax(abs(correlations)))
    lag = int(lags[i])
    x = first[limit:-limit]
    y = second[limit:-limit]
    aligned = second[limit+lag:len(second)-limit+lag]
    print(f"rate={rate} pairs={len(x)} offset={lag} offset_ms={1000*lag/rate:.3f}"
          f" correlation_zero={correlations[limit]:.4f} correlation_aligned={correlations[i]:.4f}")
    for label, signal in (("channel1",x), ("channel2",y), ("mean", (x+y)/2),
                          ("channel2_aligned",aligned), ("mean_aligned",(x+aligned)/2)):
        print(label, "RMS", round(np.sqrt(np.mean(signal**2)), 5))
    before = retained_power(x,y,rate)
    after = retained_power(x,aligned,rate)
    for (lo,hi,u), (_,_,v) in zip(before,after):
        print(f"{lo:4d}..{hi:4d} Hz: {u:.2f} dB -> {v:.2f} dB")
    if args.enroll:
        from math import gcd
        import torch
        from scipy.signal import resample_poly
        from speaker_pairs import load_encoder, normalized_embedding, signal
        torch.set_num_threads(2)
        extractor, encoder = load_encoder()
        factor = gcd(rate, 16000)
        with torch.inference_mode():
            enrollment = signal(args.enroll)
            if len(enrollment) < 6400:
                parser.error("Use at least 0.4 seconds for enrollment")
            reference = normalized_embedding(enrollment, extractor, encoder)
            versions = {"mic1": x, "mic2": y, "mean": (x+y)/2, "aligned": (x+aligned)/2}
            for label, samples in versions.items():
                audio = resample_poly(samples.astype(np.float32), 16000//factor, rate//factor)
                if len(audio) < 6400:
                    parser.error("Use at least 0.4 seconds per trial for the chapter 21 comparison")
                vector = normalized_embedding(audio, extractor, encoder)
                print(f"{label} cosine={float((reference*vector).sum()):.6f}")
    if args.figure:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(7.2, 3.4), layout="constrained")
        curve, bands = fig.subplots(1,2)
        curve.plot(lags*1000/rate, correlations, color="#165788")
        curve.scatter(1000*lag/rate, correlations[i], color="#ae4c23", zorder=3)
        curve.set(xlabel="Offset applied to channel 2 (ms)", ylabel="Signed correlation", ylim=(-1,1))
        ix = np.arange(len(before))
        bands.bar(ix-.18,[v for _,_,v in before],.36,label="Original")
        bands.bar(ix+.18,[v for _,_,v in after],.36,label="Aligned")
        bands.set(xticks=ix, xticklabels=[".2-.5",".5-1","1-2","2-4","4-8"],
                  xlabel="Frequency band (kHz)", ylabel="Retained power (dB)")
        bands.legend()
        with args.figure.open("xb") as output:
            fig.savefig(output,dpi=170,format="png")


if __name__ == "__main__":
    main()
