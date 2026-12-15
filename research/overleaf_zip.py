"""Pack research/paper/ into research/paper_overleaf.zip for Overleaf (New Project -> Upload Project).

Contains main.tex, refs.bib, the generated tables/macros, the figures (PDF) and the Bangla font.
Compile it on Overleaf with Menu -> Compiler -> XeLaTeX.

Run:  python research/overleaf_zip.py
"""
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent / "paper"
OUT = PAPER.parent / "paper_overleaf.zip"


def main():
    files = [PAPER / "main.tex", PAPER / "refs.bib", *sorted((PAPER / "generated").glob("*.tex")),
             *sorted((PAPER / "figures").glob("*.pdf")), *sorted((PAPER / "fonts").glob("*.ttf"))]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(PAPER).as_posix())
    print(f"{OUT} ({len(files)} files, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
