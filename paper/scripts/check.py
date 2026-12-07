"""Pre-submission checks: page count (LNCS limit 10), unresolved numbers and TODO markers.

    python3 scripts/check.py main                  (after latexmk; `make check` runs both)
    python3 scripts/check.py main --page-limit 0   (no page limit: the JSCE papers)

Unresolved \\res lookups render as [??system/key] in red and TODOs as [TODO: ...]; both are found
in the PDF text (pdftotext) so that markers hidden in macros are counted too. Citations BibTeX
could not resolve are read from the .blg file.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

PAGE_LIMIT = 11  # 10 pages main text + references on p. 11 (LNCS extra-page budget approved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="main")
    parser.add_argument("--page-limit", type=int, default=PAGE_LIMIT, help="0: no limit")
    args = parser.parse_args()
    name, limit = args.name, args.page_limit
    log = Path(f"{name}.log").read_text(encoding="utf-8", errors="replace")
    pages = int(re.search(r"Output written on \S+ \((\d+) pages?", log).group(1))
    over = limit > 0 and pages > limit
    text = subprocess.run(["pdftotext", "-layout", f"{name}.pdf", "-"], capture_output=True,
                          text=True, check=True).stdout  # fmt: skip
    unresolved = sorted(set(re.findall(r"\[\?\?([^\]]+)\]", text)))
    todos = re.findall(r"\[TODO: ([^\]]+)\]", text.replace("\n", " "))
    blg = Path(f"{name}.blg")
    missing = re.findall(r"I didn't find a database entry for \"([^\"]+)\"",
                         blg.read_text(encoding="utf-8", errors="replace")) if blg.exists() else []  # fmt: skip
    undefined_refs = sorted(set(re.findall(r"Reference `([^']+)' on page", log)))
    print(f"pages: {pages} (limit {limit or 'none'}){'  OVER THE LIMIT' if over else ''}")
    print(f"unresolved numbers: {len(unresolved)} {unresolved[:10]}")
    print(f"missing bib entries: {len(set(missing))} {sorted(set(missing))}")
    print(f"undefined \\ref labels: {len(undefined_refs)} {undefined_refs}")
    print(f"TODO markers: {len(todos)}")
    for t in todos:
        print(f"  - {t.strip()}")
    sys.exit(1 if over or unresolved or missing or undefined_refs or todos else 0)


if __name__ == "__main__":
    main()
