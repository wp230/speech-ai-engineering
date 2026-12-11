"""Compare a speed change with phase-vocoder time stretching at the same output length."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import soundfile as sf
from pitch_candidates import measure
from scipy.signal import resample_poly


def transform(audio, speed):
    target = round(len(audio) / speed)
    playback = resample_poly(audio, speed.denominator, speed.numerator)[:target]
    stft = librosa.stft(audio, n_fft=1024, hop_length=256)
    compressed = librosa.phase_vocoder(
        stft, rate=float(speed), hop_length=256, n_fft=1024
    )
    stretched = librosa.istft(compressed, hop_length=256, n_fft=1024, length=target)
    return {"original": audio, "playback": playback, "stretch": stretched}


def draw_comparison(directory, rate, measurements):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.3, 5.4), layout="constrained")
    axes = fig.subplots(3, 2)
    for (name, info), (whole, detail) in zip(measurements.items(), axes):
        signal, _ = sf.read(directory / (name + ".wav"))
        seconds = np.arange(len(signal)) / rate
        center = info["center_s"]
        whole.plot(seconds, signal, linewidth=0.5, color="#214e77")
        whole.axvspan(center - 0.020, center + 0.020, color="#e28f38", alpha=0.6)
        whole.set(ylabel=name, xlim=(0, measurements["original"]["samples"] / rate))
        region = abs(seconds - center) < 0.015
        detail.plot(
            (seconds[region] - center) * 1000,
            signal[region],
            linewidth=1,
            color="#884321",
        )
        if info["status"] == "measured":
            detail.set_title(f"Period estimate: {info['early_hz']:.1f} Hz", fontsize=9)
    axes[0, 0].set_title("Full waveform and 40 ms analysis window", fontsize=9)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time from mapped center (ms)")
    fig.savefig(directory / "comparison.png", dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=Fraction, default=Fraction(5, 4))
    parser.add_argument(
        "--center", type=float, required=True, help="Original vowel center in seconds"
    )
    parser.add_argument(
        "--figure", action="store_true", help="Also draw a waveform comparison PNG"
    )
    args = parser.parse_args()
    if (
        not Fraction(1, 2) <= args.speed <= 2
        or max(args.speed.numerator, args.speed.denominator) > 1000
    ):
        parser.error("Use a simple speed ratio between 1/2 and 2")
    audio, rate = sf.read(args.wav, dtype="float64")
    if audio.ndim != 1 or len(audio) < 1024 or not np.isfinite(audio).all():
        parser.error("Use a finite mono recording with at least 1024 samples")
    if not 0 <= args.center < len(audio) / rate:
        parser.error("Choose an analysis center inside the original recording")
    versions = transform(audio, args.speed)
    peak = max(np.max(abs(y)) for y in versions.values())
    common_gain = min(1.0, 0.99 / peak) if peak else 1.0
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        source_sha256=hashlib.sha256(args.wav.read_bytes()).hexdigest(),
        rate=rate,
        speed=str(args.speed),
        common_gain=common_gain,
        n_fft=1024,
        hop=256,
        variants={},
    )
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "audio"
        stage.mkdir()
        for name, samples in versions.items():
            path = stage / (name + ".wav")
            sf.write(path, common_gain * samples, rate, subtype="PCM_16")
            saved, _ = sf.read(path)
            center = (
                args.center if name == "original" else args.center / float(args.speed)
            )
            observed = measure(saved, rate, center, 40)
            report["variants"][name] = dict(
                samples=len(saved), center_s=center, **observed
            )
        if args.figure:
            draw_comparison(stage, rate, report["variants"])
        text = json.dumps(report, ensure_ascii=False, indent=2)
        (stage / "measurements.json").write_text(text + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(text)


if __name__ == "__main__":
    main()
