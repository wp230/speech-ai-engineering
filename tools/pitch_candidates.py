"""Compare spectral and repetition candidates on one WAV or the Hillenbrand vowels."""
import argparse
import csv
import hashlib
import io
import math
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

ARCHIVE_SHA = "2560548591e3a726c88549b6dc9d226995616c26874d601c69fee8b9eee9d730"
FIELDS = ["file", "center_s", "window_ms", "reference_hz", "status", "spectral_hz",
          "strongest_lag", "strongest_score", "strongest_hz",
          "early_lag", "early_score", "early_hz"]


def measure(samples, rate, center, window_ms, interval=None, *, interpolate=False):
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Expected finite samples in one mono channel.")
    mid = round(center * rate)
    half = round(window_ms * rate / 2000)
    start, stop = mid - half, mid + half
    if start < 0 or stop > len(samples) or half < 2:
        return {"status": "frame outside recording"}
    if interval and (start / rate < interval[0] or stop / rate > interval[1]):
        return {"status": "frame outside nucleus"}
    frame = samples[start:stop] - samples[start:stop].mean()
    if not np.any(frame):
        return {"status": "constant frame"}
    power = np.r_[0., np.cumsum(frame**2)]
    lags = np.arange(0, min(len(frame)-1, math.floor(rate/60)+1)+1)
    overlaps = power[len(frame)-lags] * (power[-1] - power[lags])
    products = np.correlate(frame, frame, mode="full")[len(frame)-1:][:len(lags)]
    scores = np.full(len(lags), np.nan)
    np.divide(products, np.sqrt(np.maximum(overlaps, 0)), out=scores, where=overlaps>0)
    peaks, _ = find_peaks(scores)
    peaks = peaks[(peaks >= math.ceil(rate/500)) & (peaks <= math.floor(rate/60))]
    if not len(peaks):
        return {"status": "no local peak"}
    strongest = int(peaks[np.argmax(scores[peaks])])
    early = int(peaks[scores[peaks] >= scores[strongest] - .03][0])
    magnitude = abs(np.fft.rfft(frame * np.hanning(len(frame))))
    peak_bin = 1 + np.argmax(magnitude[1:])
    result = dict(status="measured", spectral_hz=peak_bin*rate/len(frame),
                strongest_lag=strongest, strongest_score=scores[strongest],
                strongest_hz=rate/strongest, early_lag=early,
                early_score=scores[early], early_hz=rate/early)
    if interpolate:
        left, mid, right = scores[early-1:early+2]
        curvature = left - 2*mid + right
        offset = .5*(left-right)/curvature if curvature < 0 else 0.
        result["interpolated_hz"] = rate / (early + offset)
    return result


def records(archive, name):
    for raw in archive.read(name).decode("latin1").splitlines():
        fields = raw.split()
        if fields and re.fullmatch(r"[mwbg]\d\d[a-z]{2}", fields[0]):
            yield fields


def from_corpus(path, window_ms):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Archive checksum differs from the edition cited in chapter 5.")
    with ZipFile(path) as archive:
        reference = {r[0]: float(r[2]) for r in records(archive, "vowdata.dat")}
        times = {r[0]: [float(v)/1000 for v in r[1:4]] for r in records(archive, "timedata.dat")}
        if times.keys() != reference.keys():
            raise ValueError("The two annotation tables refer to different recordings.")
        for group, prefixes in [("men", "m"), ("women", "w"), ("kids", "bg")]:
            with ZipFile(io.BytesIO(archive.read(group+".zip"))) as audio:
                for key in sorted(k for k in times if k[0] in prefixes):
                    start, end, center = times[key]
                    samples, rate = sf.read(io.BytesIO(audio.read(key+".wav")))
                    yield dict(file=key, center_s=center, reference_hz=reference[key],
                               **measure(samples, rate, center, window_ms, (start, end)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--wav", type=Path)
    parser.add_argument("--center", type=float, help="Frame center in seconds for --wav")
    parser.add_argument("--window-ms", type=int, choices=(20, 40, 80), default=40)
    args = parser.parse_args()
    if args.wav and (args.center is None or not math.isfinite(args.center)):
        parser.error("--wav requires a finite --center in seconds")
    if args.archive and args.center is not None:
        parser.error("Archive mode takes center times from the study")
    if args.wav:
        samples, rate = sf.read(args.wav)
        rows = [dict(file=args.wav.name, center_s=args.center, **measure(samples, rate, args.center, args.window_ms))]
    else:
        rows = from_corpus(args.archive, args.window_ms)
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row, window_ms=args.window_ms))


if __name__ == "__main__":
    main()
