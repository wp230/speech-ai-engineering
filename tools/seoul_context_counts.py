"""Count two specified surface forms in independent Seoul Corpus transcript files."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

ARCHIVE_SHA = "dab4d35509755c6cfee7c118c2d8868aa1dddfb0367e7b50b107e5fc9a464275"
FORMS = ("사고", "사골")


def counts(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Use the original label-TextGrid.zip from OpenSLR 113")
    groups = {group: {"files": 0, "speakers": set(), "forms": Counter(),
                      "before_gukmul": Counter()} for group in ("other", "s13")}
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not re.fullmatch(r"s\d{2}[mf]\d{2}[mf]\d\.TextGrid", name):
                continue
            speaker = name[:3]
            group = groups["s13" if speaker == "s13" else "other"]
            content = archive.read(name).decode("utf-16")
            tiers = re.split(r"\bitem \[\d+\]:", content)
            if len(tiers) != 8 or 'name = "utt.ortho."' not in tiers[7]:
                raise ValueError(f"Unexpected annotation tiers in {name}")
            group["files"] += 1
            group["speakers"].add(speaker)
            for line in tiers[7].splitlines():
                match = re.fullmatch(r'\s*text = "(.*)"\s*', line)
                if not match:
                    continue
                words = unicodedata.normalize("NFC", match[1].replace('""', '"')).split()
                for i, word in enumerate(words):
                    if word in FORMS:
                        group["forms"][word] += 1
                        if i + 1 < len(words) and words[i+1] == "국물":
                            group["before_gukmul"][word] += 1
    for group in groups.values():
        group["speakers"] = len(group["speakers"])
        for key in ("forms", "before_gukmul"):
            group[key] = {word: group[key][word] for word in FORMS}
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(counts(parser.parse_args().archive), ensure_ascii=False, indent=2))
