"""Convert the reference markdown into a Word document (minimal md subset)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "参考文献整理.md"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else SRC.with_suffix(".docx")

EAST = "微软雅黑"
BODY = "Calibri"
PAGE_W = 21.0
MARGIN = 1.6
USABLE = PAGE_W - 2 * MARGIN          # 17.8 cm


def style_run(run, size=None, bold=None):
    run.font.name = BODY
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), EAST)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


TICK = chr(96)          # backtick, kept as an expression to avoid shell quoting


def add_inline(par, text, size=10):
    """Emit runs, honouring **bold** and *italic* (never nested)."""
    text = text.replace(TICK, "")
    for token in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not token:
            continue
        bold = italic = False
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            token, bold = token[2:-2], True
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            token, italic = token[1:-1], True
        r = par.add_run(token)
        style_run(r, size=size, bold=bold)
        if italic:
            r.italic = True


def flush_table(doc, rows):
    if not rows:
        return
    header, body = rows[0], rows[1:]
    ncol = max(len(header), max((len(r) for r in body), default=0))

    def cjk_len(s: str) -> int:
        """Rough display width: CJK chars count double."""
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)

    # column width proportional to its typical content length, with a floor
    weights = []
    for j in range(ncol):
        cells = [header[j]] if j < len(header) else []
        cells += [r[j] for r in body if j < len(r)]
        lens = [cjk_len(c.replace("**", "")) for c in cells] or [4]
        # use a high percentile so one long cell does not dominate
        lens.sort()
        typical = lens[int(0.8 * (len(lens) - 1))]
        weights.append(max(typical, 4) ** 0.9)
    total_w = sum(weights)
    widths = [max(1.15, USABLE * w / total_w) for w in weights]
    scale = USABLE / sum(widths)
    widths = [w * scale for w in widths]

    t = doc.add_table(rows=1, cols=ncol)
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False

    # fixed layout + tiny cell margins, otherwise the padding pushes the table
    # past the right margin even when the column widths sum to the usable width
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "45")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)

    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(sum(widths) / 2.54 * 1440)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    grid = t._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))

    def fill(cell, text, bold, size=7.5):
        cell.text = ""
        par = cell.paragraphs[0]
        par.paragraph_format.space_after = Pt(0)
        par.paragraph_format.space_before = Pt(0)
        r = par.add_run(text.replace("**", "").replace(TICK, ""))
        style_run(r, size=size, bold=bold)

    # keep the header row visible when the table breaks across pages
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for j in range(ncol):
        fill(t.rows[0].cells[j],
             header[j] if j < len(header) else "", True)
        t.rows[0].cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in body:
        cells = t.add_row().cells
        for j in range(ncol):
            fill(cells[j], row[j] if j < len(row) else "", False)

    for row in t.rows:
        for j, cell in enumerate(row.cells):
            cell.width = Cm(widths[j])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def main() -> int:
    doc = Document()
    sec = doc.sections[0]
    for attr in ("left_margin", "right_margin"):
        setattr(sec, attr, Cm(MARGIN))
    sec.top_margin = Cm(1.8)
    sec.bottom_margin = Cm(1.8)

    table_rows: list[list[str]] = []
    lines = SRC.read_text(encoding="utf-8").splitlines()

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("|"):
            cells = split_row(line)
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            table_rows.append(cells)
            continue
        if table_rows:
            flush_table(doc, table_rows)
            table_rows = []

        line = re.sub(r"^>\s?", "", line).strip()
        if not line or line == "---" or line.startswith("```"):
            continue
        if line.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, line[5:], size=10)
            for r in p.runs:
                r.bold = True
            continue
        if line.startswith("### "):
            h = doc.add_heading(level=2)
            style_run(h.add_run(line[4:].replace(TICK, "")), size=11.5, bold=True)
            continue
        if line.startswith("## "):
            h = doc.add_heading(level=1)
            style_run(h.add_run(line[3:].replace(TICK, "")), size=13.5, bold=True)
            continue
        if line.startswith("# "):
            h = doc.add_heading(level=0)
            style_run(h.add_run(line[2:].replace(TICK, "")), size=15.5, bold=True)
            continue
        m_img = re.match(r"^!\[(.*?)\]\((.+?)\)\s*$", line)
        if m_img:
            path = (SRC.parent / m_img.group(2)).resolve()
            if path.exists():
                pic = doc.add_paragraph()
                pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pic.paragraph_format.space_before = Pt(6)
                pic.paragraph_format.space_after = Pt(2)
                pic.add_run().add_picture(str(path), width=Cm(USABLE * 0.95))
            else:
                p = doc.add_paragraph()
                add_inline(p, f"[图片缺失: {m_img.group(2)}]", size=9)
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, line[2:], size=9.5)
            continue
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m:
            # literal numbers, because Word's "List Number" continues counting
            # across every list in the document
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.75)
            pf.first_line_indent = Cm(-0.75)
            pf.space_after = Pt(2)
            add_inline(p, f"{m.group(1)}. {m.group(2)}", size=9.5)
            continue
        p = doc.add_paragraph()
        add_inline(p, line, size=10)
        p.paragraph_format.space_after = Pt(3)

    if table_rows:
        flush_table(doc, table_rows)

    doc.save(DST)
    print("wrote", DST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
