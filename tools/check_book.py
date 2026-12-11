"""Check source order and the delivered chapters in an HTML or PDF build."""
import argparse
import re
import subprocess
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

from book_contents import read_parts


class ChapterPage(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_heading = False
        self.heading = []
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag == "h1":
            self.in_heading = True
        if tag == "img":
            src = dict(attrs).get("src", "")
            if src and not src.startswith(("https:", "http:", "data:", "//")):
                self.images.append(src)

    def handle_endtag(self, tag):
        if tag == "h1":
            self.in_heading = False

    def handle_data(self, data):
        if self.in_heading:
            self.heading.append(data)


def compact(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(char for char in text if char.isalnum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--html", type=Path)
    group.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1] / "manuscript"
    index = (base / "index.md").read_text(encoding="utf-8")
    parts = read_parts(index)
    entries = [entry for _, group in parts for entry in group]
    if args.html:
        index_page = (args.html / "index.html").read_text(encoding="utf-8")
        for title, _ in parts:
            if title not in index_page:
                raise ValueError(f"Missing rendered part caption: {title}")
    if args.pdf:
        raw = subprocess.check_output(["pdftotext", "-enc", "UTF-8", str(args.pdf), "-"]).decode("utf-8")
        # Ignore the contents pages; verify chapter text in actual reading order.
        text = compact(raw)
        offset = 0
    for n, slug in entries:
        source = (base / f"{slug}.md").read_text(encoding="utf-8")
        title, _, body = source.partition("\n")
        prefix = f"# {n}장 "
        if not title.startswith(prefix) or any(c in source for c in ("\ufffd", "\u00b7")):
            raise ValueError(f"Invalid chapter heading or unexpected character in {slug}")
        if args.html:
            page = ChapterPage()
            page.feed((args.html / f"{slug}.html").read_text(encoding="utf-8"))
            if compact(title[2:]) not in compact("".join(page.heading)):
                raise ValueError(f"Rendered heading mismatch in {slug}")
            for src in page.images:
                if not (args.html / src).is_file():
                    raise FileNotFoundError(f"{slug} image: {src}")
        else:
            # Typst supplies its own chapter number. Match each title followed
            # by the opening words, which do not occur in the table of contents.
            lead = body.lstrip().splitlines()[0]
            lead = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", lead)
            expected = compact(title[len(prefix):]) + compact(lead)[:18]
            position = text.find(expected, offset)
            if position < 0:
                raise ValueError(f"Missing printed chapter or opening paragraph: {slug}")
            offset = position + len(expected)
    print(f"Verified {len(entries)} chapters in reading order")


if __name__ == "__main__":
    main()
