"""Fetch the four original VCTK 0.92 microphone recordings used in chapter 21."""
import argparse
from hashlib import sha256
from pathlib import Path

from remotezip import RemoteZip


ARCHIVE = "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content"
CHECKSUMS = {
    "p225_001_mic1.flac": "2439aaaaf7edc055d4051a1c43c3130582dcb4c3f4c797936fe118208d06b1bb",
    "p225_002_mic1.flac": "dade5ee98727b5a41abdc55c25bf58d5dddae940f200924133974134942ba4fb",
    "p225_002_mic2.flac": "674337cbe843a0c21e8e406a412dc43a4f71ac292c8deca2bbd505601b79a15f",
    "p226_002_mic1.flac": "1248c579f70dc694efb9bd7231486b4de58c7bed16a57a070219709c1de6c3c4",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for four FLAC files")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new directory")
    clips = {}
    with RemoteZip(ARCHIVE, timeout=60) as archive:
        for name, expected in CHECKSUMS.items():
            speaker = name.split("_")[0]
            audio = archive.read(f"wav48_silence_trimmed/{speaker}/{name}")
            if sha256(audio).hexdigest() != expected:
                raise ValueError(f"The published bytes differ for {name}")
            clips[name] = audio
    args.output.mkdir(parents=True, exist_ok=False)
    for name, audio in clips.items():
        (args.output/name).write_bytes(audio)
        print(name, len(audio))


if __name__ == "__main__":
    main()
