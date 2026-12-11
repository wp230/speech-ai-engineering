"""Render the Sphinx book's ordered Markdown sources as a Korean review PDF."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import yaml

from book_contents import TOC, read_parts


def main():
    root = Path(__file__).resolve().parents[1]
    manuscript = root / "manuscript"
    index = (manuscript / "index.md").read_text(encoding="utf-8")
    parts = read_parts(index)
    chapters = [slug for _, entries in parts for _, slug in entries]

    with tempfile.TemporaryDirectory() as temp:
        project = Path(temp)
        shutil.copytree(manuscript / "figures", project / "figures")
        config = yaml.safe_load((root / "_quarto.yml").read_text(encoding="utf-8"))
        config["book"]["subtitle"] = "디지털 신호처리에서 발화 보조와 재활공학까지"
        config["book"]["chapters"] = [
            "index.qmd",
            *({"part": title, "chapters": [f"{slug}.qmd" for _, slug in entries]}
              for title, entries in parts),
        ]
        config["book"]["output-file"] = "speech-ai-engineering"
        # Orange Book anchors each part's miniature contents to the bottom of
        # a single page. List chapters there and keep sections in the full TOC.
        config["format"]["typst"]["include-before-body"] = [
            {"text": '#state("outline-small-depth-state").update(1)\n'
                     '#state("part-font-size-state").update(5em)'}
        ]
        (project / "_quarto.yml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        for name in ["index", *chapters]:
            source = TOC.sub("", index) if name == "index" else (manuscript / f"{name}.md").read_text(encoding="utf-8")
            # The book template numbers chapters. Keep the front matter out of
            # its counter and avoid printing the Markdown chapter number twice.
            if name == "index":
                source = re.sub(r"^(# .+)$", r"\1 {.unnumbered}", source, count=1, flags=re.M)
            else:
                source = re.sub(r"^# \d+장 ", "# ", source, count=1)
            target = project / f"{name}.qmd"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source.replace("```{.python .input}", "```{python}"), encoding="utf-8")
        subprocess.run(["quarto", "render", "--to", "typst"], cwd=project, check=True)
        output = root / "_book"
        output.mkdir(exist_ok=True)
        shutil.copy2(project / "_book/speech-ai-engineering.pdf", output)


if __name__ == "__main__":
    main()
