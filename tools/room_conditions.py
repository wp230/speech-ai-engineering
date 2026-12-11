"""Make four matched listening and ASR conditions from one reader recording."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly


RATE = 8000
BASE = "https://download.pytorch.org/torchaudio/tutorial-assets/"
DIGESTS = {
    "impulse": "fb3b9f78a7861badba4c4a74dc75398bfc8d4cc0c30cacf4381715a28b0bbcf2",
    "babb": "68c7c30f242df769349ff75f4d8afbf228c5ad269c7399f696c550a7247e795e",
}


def load_asset(kind):
    name = f"Lab41-SRI-VOiCES-rm1-{kind}-mc01-stu-clo-8000hz.wav"
    with urlopen(BASE + name, timeout=45) as response:
        raw = response.read()
    if sha256(raw).hexdigest() != DIGESTS[kind]:
        raise ValueError(f"Unexpected VOiCES asset: {name}")
    samples, rate = sf.read(BytesIO(raw))
    if rate != RATE or samples.ndim != 1:
        raise ValueError("Expected mono 8 kHz VOiCES audio")
    return samples


def rms(samples):
    return np.sqrt(np.mean(samples**2))


def prepare_conditions(dry, impulse, noise, snr_db):
    wet_full = fftconvolve(dry, impulse)
    wet = wet_full[:len(dry)]
    if rms(dry) == 0 or rms(wet) == 0:
        raise ValueError("Choose a recording with an audible speech signal.")
    wet = wet * (rms(dry) / rms(wet))
    background = np.tile(noise, (len(dry) + len(noise) - 1) // len(noise))[:len(dry)]
    if rms(background) == 0:
        raise ValueError("The selected noise segment has zero energy.")
    background = background * (rms(dry) / (rms(background) * 10**(snr_db/20)))
    conditions = {"dry": dry, "room": wet, "noise": dry + background, "both": wet + background}
    peak = max(np.max(np.abs(samples)) for samples in conditions.values())
    gain = min(1., .95 / peak)
    scaled = {name: samples * gain for name, samples in conditions.items()}
    tail = wet_full[len(dry):]
    info = dict(sample_rate=RATE, samples=len(dry), snr_db=snr_db,
                common_gain=gain, rir_samples=len(impulse), noise_source_samples=len(noise),
                omitted_tail_energy_fraction=float((tail @ tail) / (wet_full @ wet_full)))
    return scaled, info


def save_comparison(output, impulse, versions):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7.2, 5.4), layout="constrained")
    response, levels = figure.subplots(2, 1)
    response.plot(np.arange(len(impulse)) * 1000 / RATE, impulse, linewidth=.7)
    response.set(xlabel="Time from crop start (ms)", ylabel="Amplitude",
                 title="Measured room response")
    window = min(200, len(versions["dry"]))
    for name, signal in versions.items():
        frames = np.lib.stride_tricks.sliding_window_view(signal, window)[::80]
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        centers = (np.arange(len(frames)) * 80 + window / 2) / RATE
        levels.plot(centers, 20 * np.log10(np.maximum(frame_rms, 1e-6)),
                    label=name, linewidth=1, alpha=.85)
    levels.set(xlabel="Time (s)", ylabel="RMS (dB, ref. 1)",
               title="Same utterance and sample coordinates")
    levels.legend(ncol=4)
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path, help="New directory for WAV files and conditions.json")
    parser.add_argument("--snr-db", type=float, default=10)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if not -60 <= args.snr_db <= 60:
        parser.error("Choose an SNR between -60 and 60 dB")
    samples, rate = sf.read(args.audio, always_2d=True)
    if not 0 < len(samples) <= 30 * rate or not np.isfinite(samples).all():
        parser.error("Use one finite, non-empty recording, up to 30 seconds")
    factor = gcd(rate, RATE)
    dry = resample_poly(samples.mean(axis=1), RATE // factor, rate // factor)
    impulse = load_asset("impulse")[8080:10400]
    noise = load_asset("babb")
    versions, info = prepare_conditions(dry, impulse, noise, args.snr_db)
    codes = {name: np.rint(signal * 32768).astype(np.int16)
             for name, signal in versions.items()}
    info["pcm16_snr_db"] = {}
    for speech, mixture in [("dry", "noise"), ("room", "both")]:
        signal = codes[speech].astype(np.float64)
        actual_noise = codes[mixture].astype(np.float64) - signal
        signal_rms, noise_rms = rms(signal), rms(actual_noise)
        measured = 20 * np.log10(signal_rms / noise_rms) if min(signal_rms, noise_rms) > 0 else None
        info["pcm16_snr_db"][mixture] = measured
    args.output.mkdir(parents=True, exist_ok=False)
    for name, samples16 in codes.items():
        sf.write(args.output / f"{name}.wav", samples16, RATE, subtype="PCM_16")
    save_comparison(args.output / "conditions.png", impulse, versions)
    info["input_rate"] = rate
    info["input_sha256"] = sha256(args.audio.read_bytes()).hexdigest()
    report = json.dumps(info, ensure_ascii=False, indent=2)
    (args.output / "conditions.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
