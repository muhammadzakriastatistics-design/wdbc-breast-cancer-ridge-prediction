from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = 'Times New Roman'
BLACK = RGBColor(0, 0, 0)


def set_font(run, size=12, bold=None, italic=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    run.font.size = Pt(size)
    run.font.color.rgb = BLACK
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def new_doc():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.54)
    s.top_margin = s.bottom_margin = Cm(2.54)
    for name in ('Normal', 'Heading 1', 'Heading 2', 'Heading 3', 'Title', 'Caption'):
        st = d.styles[name]
        st.font.name = FONT
        st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
        st.element.rPr.rFonts.set(qn('w:ascii'), FONT)
        st.element.rPr.rFonts.set(qn('w:hAnsi'), FONT)
        st.font.color.rgb = BLACK
    d.styles['Normal'].font.size = Pt(12)
    for n, sz in (('Heading 1', 14), ('Heading 2', 12), ('Heading 3', 12)):
        h = d.styles[n]; h.font.size = Pt(sz); h.font.bold = True; h.font.italic = (n == 'Heading 3')
        h.paragraph_format.space_before = Pt(14 if n == 'Heading 1' else 10); h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True
    add_page_number(d)
    cp = d.core_properties; cp.author = "Muhammad Zakria"; cp.last_modified_by = "Muhammad Zakria"; cp.comments = ""; cp.title = ""
    return d


def add_page_number(d):
    p = d.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for t, txt in (('begin', None), (None, 'PAGE'), ('end', None)):
        if t:
            e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), t); r._r.append(e)
        else:
            e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = txt; r._r.append(e)
    set_font(r, 10)


def para(d, text='', size=12, bold=False, italic=False, align='j', space_after=6, first_indent=False, keep=False):
    p = d.add_paragraph()
    p.alignment = {'j': WD_ALIGN_PARAGRAPH.JUSTIFY, 'c': WD_ALIGN_PARAGRAPH.CENTER, 'l': WD_ALIGN_PARAGRAPH.LEFT}[align]
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if keep:
        p.paragraph_format.keep_with_next = True
    # simple **bold** markup
    parts = text.split('**')
    for i, part in enumerate(parts):
        if part:
            r = p.add_run(part); set_font(r, size, bold=(bold or i % 2 == 1), italic=italic)
    return p


def heading(d, text, level=1):
    h = d.add_heading(level=level)
    r = h.add_run(text); set_font(r, {1: 14, 2: 12, 3: 12}[level], bold=True, italic=(level == 3))
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def bullets(d, items, size=12):
    for it in items:
        p = d.add_paragraph(style='List Bullet'); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)
        parts = it.split('**')
        for i, part in enumerate(parts):
            if part:
                r = p.add_run(part); set_font(r, size, bold=(i % 2 == 1))


def shade(cell, color='D9D9D9'):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement('w:shd')
    sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), color); tcPr.append(sh)


def table(d, header, rows, widths=None, size=9.5, align_first_left=True, caption=None, left_cols=(0,)):
    if caption:
        para(d, caption, size=11, bold=True, align='l', space_after=3, keep=True)
    t = d.add_table(rows=1, cols=len(header)); t.style = 'Table Grid'; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ''; shade(c)
        r = c.paragraphs[0].add_run(h); set_font(r, size, bold=True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if i in left_cols else WD_ALIGN_PARAGRAPH.CENTER
    tr = t.rows[0]._tr; trPr = tr.get_or_add_trPr(); e = OxmlElement('w:tblHeader'); e.set(qn('w:val'), 'true'); trPr.append(e)
    for row in rows:
        newrow = t.add_row(); cells = newrow.cells
        trPr2 = newrow._tr.get_or_add_trPr(); cs = OxmlElement('w:cantSplit'); cs.set(qn('w:val'), 'true'); trPr2.append(cs)
        for i, v in enumerate(row):
            cells[i].text = ''
            r = cells[i].paragraphs[0].add_run(str(v)); set_font(r, size)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if i in left_cols else WD_ALIGN_PARAGRAPH.CENTER
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(1)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    d.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(d, path, caption, width=6.2):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    para(d, caption, size=10.5, align='j', space_after=10)


def page_break(d):
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
