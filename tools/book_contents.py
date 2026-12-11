"""Read the Sphinx contents used by both editions."""
import re


TOC = re.compile(r"^```toc\n(.*?)^```$", re.M | re.S)


def read_parts(index):
    parts = []
    for block in TOC.findall(index):
        caption = re.search(r"^:caption: (.+)$", block, re.M)
        if not caption:
            raise ValueError("Each toc block needs a part caption")
        entries = re.findall(r"^(\d+)장 [^\n]+ <([\w-]+)>$", block, re.M)
        if not entries:
            raise ValueError(f"No chapters in {caption[1]}")
        parts.append((caption[1], entries))
    numbers = [int(n) for _, entries in parts for n, _ in entries]
    if len(parts) != 8 or numbers != list(range(1, 34)):
        raise ValueError("Expected eight parts containing chapters 1 through 33 in order")
    return parts
