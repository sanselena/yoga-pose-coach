"""Builds the final report (.docx) from report_draft.md using the course template.

The template's cover page, styles, contents block and footer are kept; the body
is replaced with the Markdown content. Display formulas ($$...$$) are rendered
with matplotlib mathtext (Computer Modern) and numbered like in articles.

Run from the project root:   .venv\\Scripts\\python report\\build_docx.py
"""
import copy
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = r"C:\Users\RockSolid\Desktop\icu\seventh semester\dip\report_template.docx"
DRAFT = os.path.join(HERE, "report_draft.md")
OUT = os.path.join(HERE, "EEE451_Project_Report_Serenat_Varol.docx")
EQ_DIR = os.path.join(HERE, "figures", "equations")
CODE_FILES = ["pose_detector.py", "angles.py", "classifier.py", "poses.py", "app.py"]
TEXT_WIDTH_CM = 16.0
MAX_IMG_HEIGHT_CM = 21.0

COVER = {
    "ELECTRICAL AND ELECTRONICS DEPARTMENT": "SOFTWARE ENGINEERING DEPARTMENT",
    "EEE-206 SIGNALS AND SYSTEMS": "EEE-451 DIGITAL IMAGE PROCESSING",
    "2022-2023 Spring semester": "2026-2027 Fall semester",
    "REPORT": "YOGA POSE CLASSIFICATION PROJECT REPORT",
    "Ahmet KARTAL": "Serenat VAROL",
    "185B1004": "23LYAZ011",
    "March 15, 2023": "December 5, 2026",
}


# ------------------------------------------------------------------ helpers
def set_text(par, text):
    """Replace a paragraph's text but keep the formatting of its first run."""
    runs = par.runs
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def add_runs(par, text, size=None, font=None):
    """Very small inline Markdown: **bold**, *italic*, `code`."""
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"
        elif tok.startswith("*") and len(tok) > 1:
            r = par.add_run(tok[1:-1]); r.italic = True
        else:
            r = par.add_run(tok)
        if size:
            r.font.size = Pt(size)
        if font:
            r.font.name = font


def render_equation(latex, n):
    os.makedirs(EQ_DIR, exist_ok=True)
    path = os.path.join(EQ_DIR, f"eq{n}.png")
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(0.01, 0.01))
    # display-style fractions, as in typeset articles
    latex = latex.replace(r"\frac", r"\dfrac")
    fig.text(0, 0, f"${latex}$", fontsize=15)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    return path


def table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "808080")
        borders.append(e)
    tbl_pr.append(borders)


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


# ------------------------------------------------------------------ document
class Builder:
    def __init__(self):
        self.doc = docx.Document(TEMPLATE)
        body = self.doc.element.body
        children = list(body)
        self.sdt = next(el for el in children if el.tag == qn("w:sdt"))
        # a bulleted List Paragraph of the template, to copy its bullet numbering
        self.bullet_ppr = None
        for p in self.doc.paragraphs:
            if p.style.name == "List Paragraph" and p._p.pPr is not None and p._p.pPr.numPr is not None:
                self.bullet_ppr = copy.deepcopy(p._p.pPr)
                break
        # keep the cover and the contents block, drop the template's body
        keep_until = children.index(self.sdt)
        for el in children[keep_until + 1:]:
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        for p in self.doc.paragraphs:
            for old, new in COVER.items():
                if p.text.strip() and (p.text.strip() == old or (old == "REPORT" and p.text.strip().endswith("REPORT"))):
                    set_text(p, new)
        self.doc.core_properties.author = "Serenat Varol"
        self.doc.core_properties.title = "Yoga Pose Classification Project Report"
        self.headings = []
        self.eq_no = 0
        self.page_break()

    # body is appended after the contents block
    def p(self, style=None):
        par = self.doc.add_paragraph(style=style)
        return par

    def page_break(self):
        self.p().add_run().add_break(WD_BREAK.PAGE)

    def heading(self, level, text):
        if level == 1:
            text = re.sub(r"^\d+\.\s*", "", text)      # Heading 1 is auto-numbered by the template
        par = self.p("Heading 1" if level == 1 else "Heading 2")
        par.add_run(text)
        self.headings.append((level, text))
        if level == 1 and text.startswith("APPENDICES"):
            par.paragraph_format.page_break_before = True

    def paragraph(self, text):
        par = self.p()
        add_runs(par, text)
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def bullet(self, text):
        par = self.p("List Paragraph")
        if len(self.headings) == 1 and self.bullet_ppr is not None:
            # the scope list in section 1 uses the template's own numbered list
            par._p.remove(par._p.pPr) if par._p.pPr is not None else None
            par._p.insert(0, copy.deepcopy(self.bullet_ppr))
            add_runs(par, text)
        else:
            # other lists: plain bullets (sharing the template list would continue its numbering)
            par.paragraph_format.left_indent = Cm(1.27)
            par.paragraph_format.first_line_indent = Cm(-0.63)
            add_runs(par, "•\t" + text)
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def numbered(self, num, text):
        par = self.p("List Paragraph")
        par.paragraph_format.left_indent = Cm(1.27)
        par.paragraph_format.first_line_indent = Cm(-0.63)
        add_runs(par, f"{num}.\t{text}")
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def equation(self, latex):
        self.eq_no += 1
        path = render_equation(latex, self.eq_no)
        w, h = Image.open(path).size
        par = self.p()
        pf = par.paragraph_format
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        par.add_run("\t")
        # 15 pt glyphs rendered at 300 dpi; shown at ~11.5 pt to match the body text
        width_cm = w / 300 * 2.54 * 0.78
        par.add_run().add_picture(path, width=Cm(width_cm))
        num = par.add_run(f"\t({self.eq_no})")
        # raise the number to the vertical middle of the formula (w:position is in half-points)
        half_height_pt = width_cm * h / w / 2.54 * 72 / 2
        pos = OxmlElement("w:position")
        pos.set(qn("w:val"), str(int(round((half_height_pt - 4) * 2))))
        num._element.get_or_add_rPr().append(pos)

    def image(self, path):
        w, h = Image.open(path).size
        width = min(TEXT_WIDTH_CM, MAX_IMG_HEIGHT_CM * w / h)
        par = self.p()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(path, width=Cm(width))

    def caption(self, text):
        par = self.p("Caption")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(par, text)

    def table(self, rows):
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        table_borders(t)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.paragraphs[0].text = ""
                add_runs(cell.paragraphs[0], val, size=9)
                if i == 0:
                    for r in cell.paragraphs[0].runs:
                        r.bold = True
                    shade(cell, "E8EEF6")
        self.p()

    def code(self, lines, size=8):
        for line in lines:
            par = self.p()
            pf = par.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            r = par.add_run(line.replace("\t", "    ") if line else " ")
            r.font.name = "Consolas"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
            r.font.size = Pt(size)

    def source_appendix(self):
        for i, fn in enumerate(CODE_FILES):
            par = self.p()
            if i:
                par.paragraph_format.space_before = Pt(12)
            r = par.add_run(fn)
            r.bold = True
            r.font.color.rgb = RGBColor(0x2F, 0x5D, 0x8A)
            with open(os.path.join(ROOT, fn), encoding="utf-8") as fh:
                self.code(fh.read().rstrip("\n").split("\n"), size=7.5)

    def contents(self):
        """Rebuild the contents block: TOC field (Word refreshes the page numbers;
        Google Docs regenerates it on import) with our headings as cached entries."""
        content = self.sdt.find(qn("w:sdtContent"))
        paras = content.findall(qn("w:p"))
        title, first_entry, last_entry = paras[0], paras[1], paras[-1]
        toc1 = next(p for p in paras[1:] if p.find(".//" + qn("w:pStyle")).get(qn("w:val")) == "T1")
        toc2 = next(p for p in paras[1:] if p.find(".//" + qn("w:pStyle")).get(qn("w:val")) == "T2")
        for p in paras[1:]:
            content.remove(p)

        def entry(proto, text, begin=False, end=False):
            p = copy.deepcopy(proto)
            for child in list(p):
                if child.tag != qn("w:pPr"):
                    p.remove(child)

            def run(*elements):
                r = OxmlElement("w:r")
                for e in elements:
                    r.append(e)
                p.append(r)

            if begin:
                fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin")
                it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve")
                it.text = ' TOC \\o "1-3" \\h \\z \\u '
                sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
                run(fc); run(it); run(sep)
            t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve")
            run(t)
            if end:
                fe = OxmlElement("w:fldChar"); fe.set(qn("w:fldCharType"), "end")
                run(fe)
            content.append(p)

        n1 = 0
        for i, (level, text) in enumerate(self.headings):
            if level == 1:
                n1 += 1
                text = f"{n1}.{text}"
            entry(toc1 if level == 1 else toc2, text, begin=i == 0, end=i == len(self.headings) - 1)
        # ask Word to update the field (page numbers) when the file is opened
        settings = self.doc.settings.element
        uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true")
        settings.append(uf)

    def save(self):
        self.doc.save(OUT)


# ------------------------------------------------------------------ markdown
def build():
    b = Builder()
    text = open(DRAFT, encoding="utf-8").read()
    text = text[text.index("# 1. PURPOSE AND SCOPE"):]
    lines = text.split("\n")
    i = 0
    pending_table_caption = None
    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("$$"):
            b.equation(line.strip("$").strip())
        elif line == "[[CODE]]":
            b.source_appendix()
        elif line.startswith("```"):
            block = []
            i += 1
            while not lines[i].startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            b.code(block, size=8.5)
        elif line.startswith("### ") or line.startswith("## "):
            b.heading(2, line.lstrip("#").strip())
        elif line.startswith("# "):
            b.heading(1, line[2:].strip())
        elif line.startswith("!["):
            b.image(os.path.join(HERE, re.search(r"\(([^)]+)\)", line).group(1)))
        elif line.startswith("**Figure"):
            b.caption(line)
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            # table captions go above the table
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].startswith("**Table"):
                b.caption(lines[j].strip())
                i = j + 1
            b.table(rows)
            continue
        elif line.startswith("- "):
            b.bullet(line[2:])
        elif re.match(r"^\d+\. ", line):
            num, rest = line.split(". ", 1)
            b.numbered(num, rest)
        else:
            b.paragraph(line)
        i += 1
    b.contents()
    b.save()
    print("saved", OUT)


if __name__ == "__main__":
    build()
