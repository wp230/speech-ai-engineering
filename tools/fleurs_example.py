"""Download the Korean validation example used in chapter 15."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen


PREVIEW = "https://datasets-server.huggingface.co/first-rows?dataset=google%2Ffleurs&config=ko_kr&split=validation"
EXAMPLES = [
    (1616, "4e661e3d857e1fc982cbdd3642de80e02704144183c50a4913d98f4652dddcc9"),
    (1648, "90f4ab01258b2cc1004c2eb2323d87e9cd22e2ca9997b4b4bd2bea26a1dbb4ce"),
    (1631, "e056e29675619e6d2aba59cc274453cae78302d5ae510e056cad4aa69df470bd"),
    (1525, "09a64c22dbafe056a76d5f38cd36722a27a6a0588ceb7cf25b467c6680c23059"),
    (1527, "7f9900bcfa06edde1db072ad3760c6e9ea50671ca67cb4b3ed6607be8edbbc61"),
]


def recordings(indices):
    with urlopen(PREVIEW, timeout=30) as response:
        rows = {r["row_idx"]: r["row"] for r in json.load(response)["rows"]}
    for index in indices:
        identifier, digest = EXAMPLES[index]
        sample = rows[index]
        with urlopen(sample["audio"][0]["src"], timeout=60) as response:
            wav = response.read()
        if sample["id"] != identifier or sha256(wav).hexdigest() != digest:
            raise ValueError("FLEURS preview differs from the book's recording.")
        yield identifier, sample["transcription"], wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New WAV path")
    args = parser.parse_args()
    _, reference, wav = next(recordings([1]))
    with args.output.open("xb") as target:
        target.write(wav)
    print(reference)


if __name__ == "__main__":
    main()
