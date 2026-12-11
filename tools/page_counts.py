"""Count occupied chapter pages in the A4 Typst review edition using Poppler."""
import argparse
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from book_contents import read_parts
from check_book import compact


def report(pdf, parts):
    xml = subprocess.check_output(["pdftohtml", "-xml", "-stdout", "-i", "-zoom", "1", str(pdf)])
    document = ET.fromstring(xml)
    pages = document.findall("page")
    starts = {}
    for item in document.findall("outline/item"):
        match = re.match(r"^(\d+)\.\s", item.text or "")
        if match:
            starts[int(match[1])] = int(item.attrib["page"])
    if list(starts) != list(range(1, 34)):
        raise ValueError("Expected PDF bookmarks for chapters 1 through 33")

    images = subprocess.check_output(["pdfimages", "-list", str(pdf)]).decode("utf-8")
    occupied = {int(match[1]) for match in re.finditer(r"^\s*(\d+)\s+\d+\s+image\s", images, re.M)}
    upper_text = {}
    for page in pages:
        number = int(page.attrib["number"])
        height = float(page.attrib["height"])
        upper = []
        for element in page.findall("text"):
            value = "".join(element.itertext()).strip()
            top = float(element.attrib["top"])
            if not value:
                continue
            # Current Typst template's running heads and footers are outside this area.
            if 65 < top < height - 60:
                occupied.add(number)
                if top < height / 3:
                    upper.append(value)
        upper_text[number] = compact("".join(upper))

    dividers = []
    previous = 0
    for title, chapters in parts:
        first = starts[int(chapters[0][0])]
        candidates = [page for page in range(previous+1, first)
                      if compact(title) in upper_text[page]]
        if not candidates:
            raise ValueError(f"Could not locate printed part page: {title}")
        dividers.append(candidates[-1])
        previous = starts[int(chapters[-1][0])]

    for divider, (title, _) in zip(dividers, parts):
        page = pages[divider - 1]
        numeral = title.split("부", 1)[0]
        numeral_boxes = []
        for element in page.findall("text"):
            value = "".join(element.itertext()).strip()
            if not value:
                continue
            top, left, height, width = (float(element.attrib[key])
                                        for key in ("top", "left", "height", "width"))
            if (min(top, left) < -1 or top + height > float(page.attrib["height"]) + 1
                    or left + width > float(page.attrib["width"]) + 1):
                raise ValueError(f"Part contents exceed the edge of PDF page {divider}")
            if value == numeral and top < float(page.attrib["height"]) / 3:
                numeral_boxes.append((left, left + width, top, top + height))
        if len(numeral_boxes) == 2:
            a, b = sorted(numeral_boxes)
            if a[1] > b[0] and max(a[2], b[2]) < min(a[3], b[3]):
                raise ValueError(f"Part number overlaps the title on PDF page {divider}")

    counts = []
    for (title, entries), stop in zip(parts, [*dividers[1:], len(pages)+1]):
        first = starts[int(entries[0][0])]
        counts.append((title, first, stop-1, sum(p in occupied for p in range(first, stop))))
    return len(pages), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    index = Path(__file__).resolve().parents[1] / "manuscript/index.md"
    total, counts = report(args.pdf, read_parts(index.read_text(encoding="utf-8")))
    print("| 부 | PDF 쪽 범위 | 본문 또는 그림이 있는 쪽 |")
    print("|---|---:|---:|")
    for title, first, last, count in counts:
        print(f"| {title} | {first}–{last} | {count} |")
    print(f"\n인쇄본 전체 {total}쪽, 장 본문 {sum(row[3] for row in counts)}쪽")


if __name__ == "__main__":
    main()
