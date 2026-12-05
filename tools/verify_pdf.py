"""Verify a rendered PDF: page count, horizontal overflow, stray markdown."""

import sys
from pathlib import Path

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")

for pdf in sys.argv[1:]:
    d = pymupdf.open(pdf)
    bad = 0
    for page in d:
        xs = [s["bbox"][2]
              for b in page.get_text("dict")["blocks"]
              for l in b.get("lines", []) for s in l["spans"]]
        xs += [dr["rect"].x1 for dr in page.get_drawings()]
        if xs and max(xs) > page.rect.width - 5:
            bad += 1
    text = "".join(p.get_text() for p in d)
    print(f"{Path(pdf).name}: pages={d.page_count} overflow_pages={bad} "
          f"asterisks={text.count('*')} ticks={text.count(chr(96))}")
