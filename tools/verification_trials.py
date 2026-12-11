"""Evaluate registration counts and verification thresholds on held-out FSDD recordings."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfilt

from speaker_pairs import load_encoder, normalized_embedding, signal

ARCHIVE_SHA = "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"
SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
FIELDS = ("role", "trial", "samples", "claim", "enroll_files", "channel", "score")


def select_audio(archive):
    groups = {}
    for entry in archive.namelist():
        path = Path(entry)
        if path.parent.name != "recordings" or path.suffix != ".wav":
            continue
        digit, speaker, take = path.stem.split("_")
        if digit in ("0", "5", "9"):
            groups.setdefault((speaker, digit), []).append((int(take), entry))
    for speaker in SPEAKERS:
        for digit, roles in [
            ("0", ["register"]*3), ("5", ["develop"]*6 + ["test-five"]*6),
            ("9", ["test-nine"]*6),
        ]:
            picked = 0
            for _, entry in sorted(groups[speaker, digit]):
                payload = io.BytesIO(archive.read(entry))
                info = sf.info(payload)
                if info.frames / info.samplerate < .4:
                    continue
                payload.seek(0)
                yield roles[picked], speaker, Path(entry).stem, signal(payload)
                picked += 1
                if picked == len(roles):
                    break
            if picked != len(roles):
                raise ValueError(f"Insufficient eligible recordings for {speaker}, digit {digit}")


@torch.inference_mode()
def evaluate(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Use the FSDD ZIP revision cited in chapter 10.")
    torch.set_num_threads(2)
    extractor, encoder = load_encoder()
    band = butter(4, [350, 2000], btype="bandpass", fs=16000, output="sos")
    registration = {speaker: [] for speaker in SPEAKERS}
    probes = []
    with ZipFile(path) as archive:
        for role, who, name, audio in select_audio(archive):
            vector = normalized_embedding(audio, extractor, encoder)
            if role == "register":
                registration[who].append((name, vector))
                continue
            probes.append((role, name, len(audio), "original", vector))
            if role.startswith("test-"):
                filtered = sosfilt(band, audio).astype(np.float32)
                probes.append((role, name, len(audio), "bandpass",
                               normalized_embedding(filtered, extractor, encoder)))

    for who, entries in registration.items():
        for size in (1, 3):
            chosen = entries[:size]
            center = torch.nn.functional.normalize(torch.stack([v for _, v in chosen]).mean(0), dim=1)
            for role, trial, samples, channel, probe in probes:
                yield (role, trial, samples, who, " ".join(n for n, _ in chosen),
                       channel, float((center * probe).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output CSV path.")
    rows = list(evaluate(args.archive))
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(len(rows), "verification trials")


if __name__ == "__main__":
    main()
