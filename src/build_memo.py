"""Build reports/week1_insights_memo.pdf from reports/week1_insights_memo.md.

Run from the repository root:
    python src/build_memo.py

It understands only the few markdown pieces the memo uses: # and ## headings,
paragraphs, "- " bullets, pipe tables and ![caption](image) lines. It fails if the
PDF is not exactly 2 pages.
"""

import io
import os
import re
import sys

from PIL import Image as PilImage
from PIL import ImageChops
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

MEMO_MD = "reports/week1_insights_memo.md"
MEMO_PDF = "reports/week1_insights_memo.pdf"
CAPTION_FRACTION = 0.10  # the figure PNGs carry their own caption in the bottom 10%, the memo adds its own
MAX_FIGURE_WIDTH = 7.0 * inch
MAX_FIGURE_HEIGHT = 3.5 * inch

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.4, leading=12, spaceAfter=3)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=10, bulletIndent=0, spaceAfter=2)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=15, leading=18, spaceAfter=4)
HEADING = ParagraphStyle(
    "heading", parent=BODY, fontName="Helvetica-Bold", fontSize=11, leading=13,
    textColor=colors.HexColor("#1F3A5F"), spaceBefore=6, spaceAfter=3, keepWithNext=1,
)  # fmt: skip
CAPTION = ParagraphStyle("caption", parent=BODY, fontName="Helvetica-Oblique", fontSize=8, leading=9.5, alignment=1)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.4, leading=9, spaceAfter=0)
CELL_HEAD = ParagraphStyle("cell_head", parent=CELL, fontName="Helvetica-Bold")


def inline(text):
    """Turn a line of markdown into reportlab markup: **bold** and `code`."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', text)


def make_table(lines):
    """Build a table from markdown pipe rows (the |---| line is skipped)."""
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if set("".join(cells)) <= set(":- "):
            continue
        style = CELL_HEAD if not rows else CELL
        rows.append([Paragraph(inline(cell), style) for cell in cells])
    widths = [1.5, 1.1, 0.75, 0.4, 0.7, 1.6, 1.0]
    table = Table(rows, colWidths=[w * inch for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6ECF3")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA5B1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))  # fmt: skip
    return table


def make_figure(caption, path):
    """Load a figure, cut off its embedded caption, fit it in the size box and add the memo caption."""
    picture = PilImage.open(path)
    width, height = picture.size
    picture = picture.crop((0, 0, width, int(height * (1 - CAPTION_FRACTION))))
    # trim the white border so the plot itself gets more room
    border = ImageChops.invert(picture.convert("RGB")).getbbox()
    picture = picture.crop((max(border[0] - 10, 0), max(border[1] - 10, 0), border[2] + 10, border[3] + 10))
    width, height = picture.size
    scale = min(MAX_FIGURE_WIDTH / width, MAX_FIGURE_HEIGHT / height)
    data = io.BytesIO()
    picture.save(data, format="PNG")
    data.seek(0)
    image = Image(data, width=width * scale, height=height * scale)
    return KeepTogether([image, Paragraph(inline(caption), CAPTION), Spacer(1, 4)])


def build_story(md_path):
    """Read the markdown file and return the list of reportlab flowables."""
    folder = os.path.dirname(md_path)
    story = []
    table_lines = []
    with open(md_path, encoding="utf-8") as file:
        lines = file.read().splitlines()
    for line in lines + [""]:
        if line.startswith("|"):
            table_lines.append(line)
            continue
        if table_lines:
            story.append(make_table(table_lines))
            story.append(Spacer(1, 4))
            table_lines = []
        figure = re.fullmatch(r"!\[(.*)\]\((.*)\)", line)
        if figure:
            story.append(make_figure(figure.group(1), os.path.join(folder, figure.group(2))))
        elif line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), TITLE))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), HEADING))
        elif line.startswith("- "):
            story.append(Paragraph(inline(line[2:]), BULLET, bulletText="-"))
        elif line.strip():
            story.append(Paragraph(inline(line), BODY))
    return story


def main(pdf_path=MEMO_PDF):
    """Build the PDF and stop with an error if it is not exactly 2 pages. Returns the page count."""
    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.55 * inch, bottomMargin=0.55 * inch, title="Week 1 Insights Memo", invariant=1,  # invariant: same bytes on every rebuild
    )  # fmt: skip
    doc.build(build_story(MEMO_MD))
    print(f"Wrote {pdf_path} with {doc.page} pages")
    if doc.page != 2:
        sys.exit(f"The memo must be exactly 2 pages but it has {doc.page}.")
    return doc.page


if __name__ == "__main__":
    main()
