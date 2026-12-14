"""Static checks of the LaTeX paper (no TeX installation needed):
  - every number macro the paper uses is defined by research/report.py
  - every \\ref has a \\label, every \\cite key is in refs.bib, every \\input / figure file exists
  - braces are balanced in every .tex file

    python research/check_paper.py
"""
import re
import sys

import common as c

BUILTIN = {"newcommand", "newfontfamily", "setmainfont", "includegraphics", "bibliographystyle",
           "IEEEauthorblockN", "IEEEauthorblockA", "IEEEkeywords", "maketitle", "cmidrule", "multicolumn",
           "textwidth", "columnwidth", "linewidth", "midrule", "toprule", "bottomrule", "noindent",
           "setlength", "tabcolsep", "arraystretch", "renewcommand", "hypersetup", "urlstyle",
           "setmonofont", "setsansfont", "baselineskip", "footnotesize", "scriptsize"}


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


def main():
    paper = c.PAPER
    main_tex = strip_comments((paper / "main.tex").read_text(encoding="utf-8"))
    generated = {p.name: p.read_text(encoding="utf-8") for p in sorted(c.GENERATED.glob("*.tex"))}
    all_tex = main_tex + "".join(strip_comments(t) for t in generated.values())
    problems = []

    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", all_tex))
    used = set(re.findall(r"\\([a-z]+[A-Z][A-Za-z]*)", main_tex)) - BUILTIN
    problems += [f"undefined number macro \\{m}" for m in sorted(used - defined)]

    labels = set(re.findall(r"\\label\{([^}]+)\}", all_tex))
    refs = set(re.findall(r"\\(?:ref|autoref|eqref)\{([^}]+)\}", all_tex))
    problems += [f"\\ref without \\label: {r}" for r in sorted(refs - labels)]

    bib = (paper / "refs.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = {k.strip() for group in re.findall(r"\\cite\{([^}]+)\}", all_tex) for k in group.split(",")}
    problems += [f"unknown citation key: {k}" for k in sorted(cited - keys)]
    unused = sorted(keys - cited)

    for name in re.findall(r"\\input\{([^}]+)\}", main_tex):
        path = paper / (name if name.endswith(".tex") else name + ".tex")
        if not path.exists():
            problems.append(f"missing \\input file: {name}")
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex):
        if not any((paper / f"{name}{ext}").exists() for ext in ("", ".pdf", ".png")):
            problems.append(f"missing figure: {name}")

    for fname, text in [("main.tex", main_tex)] + [(k, strip_comments(v)) for k, v in generated.items()]:
        clean = re.sub(r"\\[{}]", "", text)
        if clean.count("{") != clean.count("}"):
            problems.append(f"unbalanced braces in {fname}: {clean.count('{')} vs {clean.count('}')}")
        for env in set(re.findall(r"\\begin\{(\w+\*?)\}", clean)):
            if clean.count(f"\\begin{{{env}}}") != clean.count(f"\\end{{{env}}}"):
                problems.append(f"unbalanced environment {env} in {fname}")

    if problems:
        print("PAPER CHECK FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    c.log(f"paper check ok: {len(used)} number macros, {len(cited)} citations, {len(refs)} refs"
          + (f" (unused bib entries: {', '.join(unused)})" if unused else ""))


if __name__ == "__main__":
    main()
