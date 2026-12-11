"""Download the Korean validation example used in chapter 15."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New WAV path")
    args = parser.parse_args()
    url = "https://datasets-server.huggingface.co/first-rows?dataset=google%2Ffleurs&config=ko_kr&split=validation"
    with urlopen(url, timeout=30) as response:
        rows = json.load(response)["rows"]
    sample = next(row["row"] for row in rows if row["row_idx"] == 1 and row["row"]["id"] == 1648)
    with urlopen(sample["audio"][0]["src"], timeout=60) as response:
        wav = response.read()
    if sha256(wav).hexdigest() != "90f4ab01258b2cc1004c2eb2323d87e9cd22e2ca9997b4b4bd2bea26a1dbb4ce":
        raise ValueError("Dataset preview changed; the chapter comparison uses a different recording.")
    with args.output.open("xb") as target:
        target.write(wav)
    print(sample["transcription"])


if __name__ == "__main__":
    main()
