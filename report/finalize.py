"""Final build: list every \\todo{} and \\eric{} left in the report, and strip them once they are resolved.

  python report/finalize.py            # list what is left, change nothing
  python report/finalize.py --yes      # delete every \\todo{...} and \\eric{...} call

Without --yes nothing is written. With --yes the whole call is deleted, text and all, so read the listing
first: an unresolved \\todo{0.82? Eric to confirm} would otherwise leave "Cohen's $\\kappa$ = ." in the report.
A backup goes to report/main.tex.bak. The macro definitions stay, so a later draft can use them again.
"""

import argparse
import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parent / "main.tex"


def calls(s, name):
    """[(start, end, inner)] for every \\name{...}, matching braces so nested ones survive."""
    out = []
    for m in re.finditer(r"\\" + name + r"\{", s):
        i, depth = m.end(), 1
        while i < len(s) and depth:
            if s[i] == "\\":
                i += 2
                continue
            depth += {"{": 1, "}": -1}.get(s[i], 0)
            i += 1
        if depth:
            print(f"unbalanced \\{name}{{ at character {m.start()}", file=sys.stderr)
            sys.exit(2)
        out.append((m.start(), i, s[m.end():i - 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="actually delete the calls")
    args = ap.parse_args()
    s = TEX.read_text()
    found = {n: calls(s, n) for n in ("todo", "eric")}
    line = lambda i: s.count("\n", 0, i) + 1
    for n in ("todo", "eric"):
        print(f"\n\\{n}: {len(found[n])}")
        for a, _, inner in found[n]:
            one = " ".join(inner.split())
            print(f"  line {line(a)}: {one[:100]}{'...' if len(one) > 100 else ''}")
    total = sum(len(v) for v in found.values())
    if not total:
        print("\nnothing left to strip")
        return
    if not args.yes:
        print(f"\n{total} calls. Nothing written. Re-run with --yes once each one above is resolved.")
        return
    spans = sorted(found["todo"] + found["eric"], reverse=True)
    for a, b, _ in spans:
        s = s[:a] + s[b:]
    s = re.sub(r"[ \t]+\n", "\n", s)          # trailing space left where a call ended a line
    s = re.sub(r"[ \t]{2,}", " ", s)          # double space left mid-sentence
    TEX.with_suffix(".tex.bak").write_text(TEX.read_text())
    TEX.write_text(s)
    print(f"\nremoved {total} calls; backup at {TEX.with_suffix('.tex.bak').name}")
    print("now: cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main")


if __name__ == "__main__":
    main()
