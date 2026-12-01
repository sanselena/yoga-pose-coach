"""Converts report_draft.md into Google Docs API batchUpdate requests.

Output: report/gdoc/batch_XX.json (each a list of requests, applied in order),
plus report/figures/gdoc_eq*.png (full-width equation images with the number on
the right, since the Docs API has no tab stops or equation objects).
Images are referenced by their raw GitHub URLs, so they must be pushed first.
Tables are written as [[TABLE n]] placeholders and filled in afterwards.

Run from the project root:   .venv\\Scripts\\python report\\build_gdoc.py
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = "https://raw.githubusercontent.com/sanselena/yoga-pose-coach/main/report/"
OUT_DIR = os.path.join(HERE, "gdoc")
TEXT_W = 451.0                      # A4 width 595 pt - 2 x 72 pt margins
MAX_H = 560.0
CHUNK = 9000                        # characters of text per batch
CODE_FILES = ["pose_detector.py", "angles.py", "classifier.py", "poses.py", "app.py"]


def u16(s):
    return len(s.encode("utf-16-le")) // 2


def equation_image(latex, n):
    path = os.path.join(HERE, "figures", f"gdoc_eq{n}.png")
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(6.26, 0.62))
    fig.text(0.5, 0.5, "$" + latex.replace(r"\frac", r"\dfrac") + "$", fontsize=13,
             ha="center", va="center")
    fig.text(0.995, 0.5, f"({n})", fontsize=11, ha="right", va="center", family="Calibri")
    fig.savefig(path, dpi=300, transparent=False, facecolor="white")
    plt.close(fig)
    return path


class Doc:
    def __init__(self):
        self.cur = 1                 # insertion index (before the final newline)
        self.batches, self.reqs, self.chars = [], [], 0
        self.code_ranges, self.tables = [], []

    def flush(self):
        if self.reqs:
            self.batches.append(self.reqs)
            self.reqs, self.chars = [], 0

    def _insert(self, text):
        start = self.cur
        self.reqs.append({"insertText": {"location": {"index": start}, "text": text}})
        self.cur += u16(text)
        self.chars += len(text)
        return start

    def _pstyle(self, start, end, **style):
        self.reqs.append({"updateParagraphStyle": {"range": {"startIndex": start, "endIndex": end},
                          "paragraphStyle": style, "fields": ",".join(style)}})

    def _tstyle(self, start, end, **style):
        if end > start:
            self.reqs.append({"updateTextStyle": {"range": {"startIndex": start, "endIndex": end},
                              "textStyle": style, "fields": ",".join(style)}})

    def para(self, md_text, named="NORMAL_TEXT", align="JUSTIFIED", size=None, bold=None,
             italic=None, page_break=False, space_below=6, font=None, keep_next=False):
        # strip inline markdown, remember bold / italic / code spans
        spans, plain = [], ""
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", md_text):
            if not tok:
                continue
            kind = None
            if tok.startswith("**"):
                tok, kind = tok[2:-2], "b"
            elif tok.startswith("`"):
                tok, kind = tok[1:-1], "c"
            elif tok.startswith("*") and len(tok) > 1:
                tok, kind = tok[1:-1], "i"
            if kind:
                spans.append((u16(plain), u16(plain) + u16(tok), kind))
            plain += tok
        start = self._insert(plain + "\n")
        end = self.cur
        style = {"namedStyleType": named, "alignment": align,
                 "spaceBelow": {"magnitude": space_below, "unit": "PT"}}
        if page_break:
            style["pageBreakBefore"] = True
        if keep_next:
            style["keepWithNext"] = True
        self._pstyle(start, end, **style)
        ts = {}
        if size:
            ts["fontSize"] = {"magnitude": size, "unit": "PT"}
        if bold is not None:
            ts["bold"] = bold
        if italic is not None:
            ts["italic"] = italic
        if font:
            ts["weightedFontFamily"] = {"fontFamily": font}
        if ts:
            self._tstyle(start, end - 1, **ts)
        for a, b, kind in spans:
            if kind == "b":
                self._tstyle(start + a, start + b, bold=True)
            elif kind == "i":
                self._tstyle(start + a, start + b, italic=True)
            else:
                self.code_ranges.append((start + a, start + b))
        if self.chars > CHUNK:
            self.flush()
        return start, end

    def image(self, rel_path, width=None):
        local = os.path.join(HERE, rel_path)
        w, h = Image.open(local).size
        width = width or min(TEXT_W, MAX_H * w / h)
        start = self._insert("\n")
        self.reqs.append({"insertInlineImage": {"location": {"index": start},
                          "uri": RAW + rel_path.replace("\\", "/"),
                          "objectSize": {"width": {"magnitude": width, "unit": "PT"},
                                         "height": {"magnitude": width * h / w, "unit": "PT"}}}})
        self.cur += 1
        self._pstyle(start, self.cur, alignment="CENTER", keepWithNext=True,
                     spaceBelow={"magnitude": 2, "unit": "PT"}, namedStyleType="NORMAL_TEXT")
        self.flush()

    def bullets(self, items, numbered=False):
        first = None
        for text in items:
            s, e = self.para(text, space_below=2)
            first = s if first is None else first
        self.reqs.append({"createParagraphBullets": {
            "range": {"startIndex": first, "endIndex": self.cur - 1},
            "bulletPreset": "NUMBERED_DECIMAL_ALPHA_ROMAN" if numbered else "BULLET_DISC_CIRCLE_SQUARE"}})
        self.flush()      # bullets remove characters? no, but keep batches simple

    def code(self, lines, size=7.5):
        text = "\n".join(l if l else " " for l in lines)
        start = self._insert(text + "\n")
        self._pstyle(start, self.cur, namedStyleType="NORMAL_TEXT", alignment="START",
                     spaceBelow={"magnitude": 0, "unit": "PT"}, lineSpacing=100)
        self._tstyle(start, self.cur - 1, fontSize={"magnitude": size, "unit": "PT"})
        self.code_ranges.append((start, self.cur - 1))
        self.flush()


def build():
    d = Doc()
    # ----------------------------------------------------------------- cover
    d.image("figures/logo.png", width=160)
    for t in ["", "FACULTY OF ENGINEERING", "SOFTWARE ENGINEERING DEPARTMENT",
              "EEE-451 DIGITAL IMAGE PROCESSING"]:
        d.para(t, align="CENTER", bold=bool(t), size=13)
    d.para("2026-2027 Fall semester", align="CENTER", size=12)
    d.para("", align="CENTER")
    d.para("YOGA POSE CLASSIFICATION PROJECT REPORT", align="CENTER", bold=True, size=16, space_below=30)
    for t in ["Serenat VAROL", "23LYAZ011"]:
        d.para(t, align="CENTER", size=13)
    d.para("", align="CENTER")
    d.para("December 5, 2026", align="CENTER", size=12, space_below=60)
    d.para("**Lecturer:** Prof. Dr. Mehmet SEZGİN", align="CENTER", size=12)
    d.para("CONTENTS", align="CENTER", bold=True, size=14, page_break=True, space_below=12)
    d.para("[Insert > Table of contents here]", align="CENTER", italic=True)

    # ----------------------------------------------------------------- body
    text = open(os.path.join(HERE, "report_draft.md"), encoding="utf-8").read()
    lines = text[text.index("# 1. PURPOSE AND SCOPE"):].split("\n")
    eq = tab = 0
    first_h1 = True
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("$$"):
            eq += 1
            equation_image(line.strip("$").strip(), eq)
            d.image(f"figures/gdoc_eq{eq}.png", width=TEXT_W)
        elif line == "[[CODE]]":
            for fn in CODE_FILES:
                d.para(fn, bold=True, align="START", space_below=2, keep_next=True)
                d.code(open(os.path.join(ROOT, fn), encoding="utf-8").read().rstrip("\n").split("\n"))
        elif line.startswith("```"):
            block = []
            i += 1
            while not lines[i].startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            d.code(block, size=8.5)
        elif line.startswith("# "):
            title = line[2:].strip()
            d.para(title, named="HEADING_1", align="START", size=14, bold=True,
                   page_break=first_h1 or title.endswith("APPENDICES"), space_below=6, keep_next=True)
            first_h1 = False
        elif line.startswith("## ") or line.startswith("### "):
            d.para(line.lstrip("#").strip(), named="HEADING_2", align="START", size=12, bold=True,
                   keep_next=True)
        elif line.startswith("!["):
            d.image(re.search(r"\(([^)]+)\)", line).group(1))
        elif line.startswith("**Figure") or line.startswith("**Table"):
            d.para(line, align="CENTER", italic=True, size=9, space_below=10)
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].startswith("**Table"):
                d.para(lines[j].strip(), align="CENTER", italic=True, size=9, space_below=4, keep_next=True)
                i = j + 1
            tab += 1
            d.para(f"[[TABLE {tab}]]", align="CENTER")
            d.tables.append(rows)
            continue
        elif line.startswith("- ") or re.match(r"^\d+\. ", line):
            numbered = not line.startswith("- ")
            items = []
            while i < len(lines) and (lines[i].startswith("- ") or re.match(r"^\d+\. ", lines[i])):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i].rstrip()))
                i += 1
            d.bullets(items, numbered=numbered)
            continue
        else:
            d.para(line)
        i += 1
    d.flush()

    # final pass: body font, code font
    last = [{"updateTextStyle": {"range": {"startIndex": 1, "endIndex": d.cur},
             "textStyle": {"weightedFontFamily": {"fontFamily": "Calibri"}}, "fields": "weightedFontFamily"}}]
    for a, b in d.code_ranges:
        last.append({"updateTextStyle": {"range": {"startIndex": a, "endIndex": b},
                     "textStyle": {"weightedFontFamily": {"fontFamily": "Consolas"}},
                     "fields": "weightedFontFamily"}})
    d.batches.append(last)

    os.makedirs(OUT_DIR, exist_ok=True)
    for f in os.listdir(OUT_DIR):
        os.remove(os.path.join(OUT_DIR, f))
    for k, b in enumerate(d.batches):
        with open(os.path.join(OUT_DIR, f"batch_{k:02d}.json"), "w", encoding="utf-8") as fh:
            json.dump(b, fh, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(OUT_DIR, "tables.json"), "w", encoding="utf-8") as fh:
        json.dump(d.tables, fh, ensure_ascii=False)
    print(len(d.batches), "batches,", eq, "equations,", tab, "tables, end index", d.cur)


if __name__ == "__main__":
    build()
