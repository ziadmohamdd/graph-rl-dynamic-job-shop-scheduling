"""Small helpers around python-docx for building the report."""
import os

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


class Report:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.line_spacing = 1.0
        for name in ["List Bullet", "List Number"]:
            ls = self.doc.styles[name]
            ls.paragraph_format.space_after = Pt(2)
            ls.paragraph_format.line_spacing = 1.0
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Cm(2.0)
            s.top_margin = s.bottom_margin = Cm(1.8)
        for lvl, size, before in [(1, 14, 10), (2, 12, 7), (3, 11, 5)]:
            h = self.doc.styles[f"Heading {lvl}"]
            h.font.name = "Calibri"
            h.font.size = Pt(size)
            h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(3)
        self.n_fig = 0
        self.n_tab = 0

    # ---------------------------------------------------------------- text
    def h(self, text, level=1):
        return self.doc.add_heading(text, level=level)

    def p(self, text="", bold_prefix=None, italic=False, align=None, size=None):
        para = self.doc.add_paragraph()
        if bold_prefix:
            r = para.add_run(bold_prefix)
            r.bold = True
        self._rich(para, text, italic, size)
        if align == "center":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "justify":
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return para

    def _rich(self, para, text, italic=False, size=None):
        """Supports **bold** segments inside text."""
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            r = para.add_run(part)
            r.bold = i % 2 == 1
            r.italic = italic
            if size:
                r.font.size = Pt(size)

    def bullets(self, items, style="List Bullet"):
        for it in items:
            para = self.doc.add_paragraph(style=style)
            self._rich(para, it)

    def numbered(self, items):
        self.bullets(items, "List Number")

    def eq(self, text):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = para.add_run(text)
        r.italic = True
        r.font.name = "Cambria Math"
        return para

    def code(self, text):
        para = self.doc.add_paragraph()
        r = para.add_run(text)
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        para.paragraph_format.left_indent = Cm(0.5)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F4F4")
        para._p.get_or_add_pPr().append(shd)
        return para

    def page_break(self):
        self.doc.add_page_break()

    # ---------------------------------------------------------------- figures / tables
    def figure(self, path, caption, width_cm=15.5):
        if not os.path.exists(path):
            self.p(f"[missing figure: {os.path.basename(path)}]", italic=True)
            return
        self.doc.add_picture(path, width=Cm(width_cm))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(0)
        self.n_fig += 1
        c = self.doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(f"Figure {self.n_fig}. ")
        r.bold = True
        r.font.size = Pt(9)
        r2 = c.add_run(caption)
        r2.font.size = Pt(9)
        return self.n_fig

    def table(self, df: pd.DataFrame, caption, font=8.5, col_widths=None, highlight_row=None):
        self.n_tab += 1
        c = self.doc.add_paragraph()
        c.paragraph_format.space_before = Pt(4)
        c.paragraph_format.space_after = Pt(2)
        c.paragraph_format.keep_with_next = True
        r = c.add_run(f"Table {self.n_tab}. ")
        r.bold = True
        r.font.size = Pt(9)
        r2 = c.add_run(caption)
        r2.font.size = Pt(9)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, col in enumerate(df.columns):
            cell = t.rows[0].cells[i]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(col))
            run.bold = True
            run.font.size = Pt(font)
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
        for ri, (_, row) in enumerate(df.iterrows()):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                run = cells[i].paragraphs[0].add_run("" if (isinstance(v, float) and pd.isna(v)) else str(v))
                run.font.size = Pt(font)
                cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
                if highlight_row is not None and ri == highlight_row:
                    run.bold = True
        if col_widths:
            for row in t.rows:
                for i, w in enumerate(col_widths):
                    row.cells[i].width = Cm(w)
        for row in t.rows[:-1]:  # keep the table on one page
            for cell in row.cells:
                cell.paragraphs[0].paragraph_format.keep_with_next = True
        gap = self.doc.add_paragraph()
        gap.paragraph_format.space_after = Pt(2)
        gap.add_run().font.size = Pt(4)
        return self.n_tab

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.doc.save(path)
