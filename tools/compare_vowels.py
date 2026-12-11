"""Inspect pitch and formant candidates in two recordings at known times."""
import argparse
import io
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import freqz, lfilter, resample_poly


RATE = 10000
HALF_FRAME = 200  # 20 ms on each side


def inspect(audio, rate, center, order, axes):
    if rate < RATE or not np.isfinite(audio).all():
        raise ValueError("Use finite samples at a sample rate of at least 10 kHz.")
    divisor = gcd(rate, RATE)
    y = resample_poly(audio, RATE // divisor, rate // divisor)
    mid = round(center * RATE)
    start, stop = mid - HALF_FRAME, mid + HALF_FRAME
    if start < 0 or stop > len(y):
        raise ValueError("The entire 40 ms frame must lie inside the recording.")
    frame = y[start:stop]
    time_ms = 1000 * np.arange(len(frame)) / RATE
    axes[0].plot(time_ms, frame, color="#165788", linewidth=1)
    axes[0].set(xlabel="Time in frame (ms)", ylabel="Amplitude", xlim=(0, 40))

    # center=False makes the single pitch estimate belong to exactly this frame.
    pitch, voiced, _ = librosa.pyin(frame, sr=RATE, fmin=65, fmax=500,
                                     frame_length=len(frame), center=False)
    window = np.hamming(len(frame))
    spectrum = abs(np.fft.rfft(frame * window, n=2048))
    hz = np.fft.rfftfreq(2048, 1/RATE)
    axes[1].plot(hz, relative_db(spectrum), color="#165788", linewidth=1, label="Spectrum")
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Relative level (dB)",
                xlim=(0, 4000), ylim=(-65, 3))
    result = dict(start_s=start/RATE, stop_s=stop/RATE, f0_hz=None, formants_hz=[])
    if not voiced[0] or np.ptp(frame) < 1e-6:
        axes[1].legend()
        return result

    result["f0_hz"] = round(float(pitch[0]), 1)
    emphasized = lfilter([1, -.97], [1], y)[start:stop]
    coefficients = librosa.lpc(emphasized * window, order=order)
    roots = np.roots(coefficients)
    candidates = []
    for root in roots:
        if root.imag <= 0 or not 0 < abs(root) < 1:
            continue
        frequency = np.angle(root) * RATE / (2*np.pi)
        bandwidth = -RATE * np.log(abs(root)) / np.pi
        if 150 < frequency < 4500 and bandwidth < 500:
            candidates.append(round(float(frequency)))
    result["formants_hz"] = sorted(candidates)[:3]
    freq, envelope = freqz([1], coefficients, worN=2048, fs=RATE)
    axes[1].plot(freq, relative_db(abs(envelope)), color="#ab412c", label="LPC envelope")
    for k in range(1, 5):
        axes[1].axvline(k * pitch[0], color="#527254", linestyle=":", alpha=.75,
                        label="First 4 harmonics" if k == 1 else None)
    axes[1].legend(fontsize=8)
    return result


def relative_db(magnitude):
    peak = np.max(magnitude)
    if peak == 0:
        return np.full(magnitude.shape, -80.)
    return 20*np.log10(np.maximum(magnitude/peak, 1e-4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for measurements and the figure")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path, help="Original Hillenbrand h95-alldata.zip")
    mode.add_argument("--wav", nargs=2, type=Path, help="Two local mono recordings, in order")
    parser.add_argument("--centers", type=float, nargs=2, help="Frame centers in seconds")
    parser.add_argument("--intervals", type=float, nargs=4, metavar=("A0","A1","B0","B1"),
                        help="Annotated vowel onset and offset in seconds for each WAV")
    parser.add_argument("--order", type=int, default=12, choices=range(6, 21))
    args = parser.parse_args()
    listener_votes = {}
    if args.archive:
        names = ["m01ah.wav", "m01iy.wav"]
        with ZipFile(args.archive) as outer, ZipFile(io.BytesIO(outer.read("men.zip"))) as inner:
            examples = {name: inner.read(name) for name in names}
            rows = [line.split() for line in outer.read("timedata.dat").decode("latin1").splitlines()]
            categories = "iy ih ei eh ae ah aw oa oo uw uh er".split()
            for line in outer.read("iddata.dat").decode("latin1").splitlines():
                fields = line.split()
                if fields and fields[0] in {"m01ah.w", "m01iy.w"}:
                    counts = [int(v) for v in fields[2:14]]
                    if len(counts) != len(categories) or sum(counts) != 20:
                        raise ValueError("Unexpected response counts in iddata.dat")
                    listener_votes[Path(fields[0]).stem] = dict(zip(categories, counts))
            if len(listener_votes) != len(names):
                raise ValueError("Missing original listener responses")
        annotation = {r[0]: [float(v)/1000 for v in r[1:]] for r in rows
                      if r and r[0]+".wav" in names}
        inputs = [io.BytesIO(examples[name]) for name in names]
        marks = [annotation[Path(name).stem] for name in names]
        centers = args.centers or [row[2] for row in marks]
        intervals = [row[:2] for row in marks]
    else:
        if not args.centers:
            parser.error("Choose a center time for each local recording with --centers.")
        inputs = args.wav
        names = [path.name for path in inputs]
        centers = args.centers
        intervals = [None, None]
    if args.intervals:
        intervals = [args.intervals[:2], args.intervals[2:]]

    fig, rows = plt.subplots(2, 2, figsize=(10, 5.6), layout="constrained")
    measurements = []
    for name, src, center, interval, axes in zip(names, inputs, centers, intervals, rows):
        audio, rate = sf.read(src, dtype="float64")
        if audio.ndim != 1 or not np.isfinite(center):
            parser.error("Use mono recordings and finite center times.")
        record = inspect(audio, rate, center, args.order, axes)
        reason = None
        if interval is not None:
            left, right = interval
            if not 0 <= left < right <= len(audio)/rate:
                parser.error("Vowel boundaries must lie inside their recording.")
            if record["start_s"] < left or record["stop_s"] > right:
                reason = "outside vowel interval"
        if record["f0_hz"] is None and reason is None:
            reason = "no voiced pitch estimate"
        if args.archive:
            record["original_listener_votes"] = listener_votes[Path(name).stem]
        record["vowel_interval_s"] = interval
        record["withheld_reason"] = reason
        record["vowel_f0_hz"] = record["f0_hz"] if reason is None else None
        record["vowel_formants_hz"] = record["formants_hz"] if reason is None else []
        axes[0].set_title(f"{Path(name).stem}, center {center:.3f} s")
        axes[1].set_title("Spectrum and fitted envelope")
        measurements.append(dict(file=name, rate=rate, lpc_order=args.order, **record))

    report = json.dumps(measurements, indent=2, ensure_ascii=False)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in examples.items():
        (args.output / name).write_bytes(data)
    fig.savefig(args.output / "comparison.png", dpi=140)
    plt.close(fig)
    (args.output / "measurements.json").write_text(report+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
