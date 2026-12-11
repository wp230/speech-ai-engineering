"""Compare microphone F0 to the PTDB-TUG laryngograph reference on shared prompts."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from matplotlib.figure import Figure

from track_recording import track


BASE = "https://www2.spsc.tugraz.at/databases/PTDB-TUG/SPEECH%20DATA"
MANIFEST = Path(__file__).resolve().parents[1] / "experiments/ptdb-files.sha256"
CASES = [f"{group}{i:02d}_sa{j}" for group in "FM" for i in range(1, 11) for j in (1, 2)]


def asset(folder, name, hashes, fetch):
    path = folder / name
    if not path.exists() and fetch:
        kind, speaker, _ = name.split("_")
        group = "FEMALE" if speaker.startswith("F") else "MALE"
        response = requests.get(f"{BASE}/{group}/{kind.upper()}/{speaker}/{name}", timeout=45)
        response.raise_for_status()
        data = response.content
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"Download checksum mismatch: {name}")
        with path.open("xb") as destination:
            destination.write(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError(f"Input checksum mismatch: {name}")
    return path


def compare(rows, reference, threshold):
    scores, estimates = rows[:, 2], rows[:, 3]
    voiced = reference > 0
    predicted = (scores >= threshold) & (estimates > 0)
    paired = voiced & predicted
    gross = np.abs(estimates[paired] / reference[paired] - 1) > .20
    integer_error = np.abs(1200 * np.log2(estimates[paired] / reference[paired]))
    smooth_error = np.abs(1200 * np.log2(rows[paired, 4] / reference[paired]))

    def median(values):
        return round(float(np.median(values)), 3) if len(values) else ""

    return dict(frames=len(voiced), reference_voiced=int(sum(voiced)),
                false_voiced=int(sum(predicted & ~voiced)), missed=int(sum(voiced & ~predicted)),
                both_voiced=int(sum(paired)), gross=int(sum(gross)),
                reference_median_hz=median(reference[voiced]),
                paired_reference_median_hz=median(reference[paired]),
                paired_mic_median_hz=median(estimates[paired]), mic_median_hz=median(estimates[predicted]),
                interpolated_closer=int(sum(smooth_error < integer_error)),
                integer_abs_cents_sum=round(float(integer_error.sum()), 3),
                interpolated_abs_cents_sum=round(float(smooth_error.sum()), 3))


def plot_case(output, mic, lar, rows, reference):
    figure = Figure(figsize=(7.2, 5.6), layout="constrained")
    mic_ax, lar_ax, pitch_ax = figure.subplots(3, 1, height_ratios=[1, 1, 1.5])
    for path, ax, title in ((mic, mic_ax, "Microphone"), (lar, lar_ax, "Laryngograph")):
        signal, rate = sf.read(path)
        start, stop = round(3.46 * rate), round(3.50 * rate)
        ax.plot(np.arange(start, stop) * 1000 / rate, signal[start:stop], linewidth=1)
        ax.set(title=title, ylabel="PCM / full scale", xlabel="Time in recording (ms)")
    centers, strength, hz = rows[:, 1:4].T
    pitch_ax.scatter(centers[reference > 0], reference[reference > 0], s=10,
                     label="Laryngograph reference", color="black")
    accepted = (strength >= .70) & (hz > 0)
    pitch_ax.scatter(centers[accepted], hz[accepted], s=12, facecolors="none",
                     edgecolors="tab:blue", label="Microphone candidate")
    pitch_ax.axvspan(3.46, 3.50, alpha=.18, color="tab:orange")
    pitch_ax.set(xlim=(3.1, 4.2), xlabel="Time in recording (s)", ylabel="F0 (Hz)")
    pitch_ax.legend(fontsize=8)
    with output.open("xb") as handle:
        figure.savefig(handle, format="png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing original files")
    parser.add_argument("--case", choices=CASES, action="append", help="Default: all 40 recordings")
    parser.add_argument("--offset-ms", type=int, choices=(6, 16, 26), default=16,
                        help="Assumed time of reference row zero")
    parser.add_argument("--figure", type=Path, help="Plot F01_sa1 at the nominal 16 ms offset")
    args = parser.parse_args()
    cases = args.case or CASES
    if args.figure and ("F01_sa1" not in cases or args.offset_ms != 16):
        parser.error("--figure requires F01_sa1 and the 16 ms origin")
    args.folder.mkdir(parents=True, exist_ok=True)
    hashes = {name: digest for digest, name in (s.split() for s in MANIFEST.read_text().splitlines())}
    writer = None
    for case in cases:
        mic = asset(args.folder, f"mic_{case}.wav", hashes, args.fetch)
        ref = asset(args.folder, f"ref_{case}.f0", hashes, args.fetch)
        original = np.loadtxt(ref)[:, 0]
        # Score identical reference rows under all three origin conventions.
        duration = sf.info(mic).duration
        rows = np.array([r for r in track(mic, args.offset_ms)
                         if 2 <= r[0] < len(original) and .026 + .01*r[0] + .020 <= duration])
        idx = rows[:, 0].astype(int)
        reference = original[idx]
        active = np.flatnonzero(reference > 0)
        for region, bounds in [("full", slice(None)), ("between_voiced", slice(active[0], active[-1]+1))]:
            for threshold in (.55, .70, .85):
                row = dict(file=case, offset_ms=args.offset_ms, region=region, threshold=threshold,
                           **compare(rows[bounds], reference[bounds], threshold))
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
        if args.figure and case == "F01_sa1":
            lar = asset(args.folder, "lar_F01_sa1.wav", hashes, args.fetch)
            plot_case(args.figure, mic, lar, rows, reference)


if __name__ == "__main__":
    main()
