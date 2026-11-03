"""Render a CV from Markdown to a text-based PDF with embedded fonts."""

import re
from html import escape
from pathlib import Path

import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate

_FONTS = Path(reportlab.__file__).parent / "fonts"
_ACCENT = colors.HexColor("#184C70")


def _register_fonts() -> None:
    if "CVSans" in pdfmetrics.getRegisteredFontNames():
        return
    # TrueType fonts are embedded in the file, unlike the built-in base-14 fonts.
    pdfmetrics.registerFont(TTFont("CVSans", str(_FONTS / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("CVSans-Bold", str(_FONTS / "VeraBd.ttf")))
    pdfmetrics.registerFontFamily("CVSans", normal="CVSans", bold="CVSans-Bold")


def _styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="CVSans", fontSize=10, leading=13)
    return {
        "name": ParagraphStyle("name", fontName="CVSans-Bold", fontSize=20, leading=24, spaceAfter=6),
        "section": ParagraphStyle("section", fontName="CVSans-Bold", fontSize=11, leading=13,
                                  spaceBefore=8, spaceAfter=4, textColor=_ACCENT),
        "body": ParagraphStyle("body", spaceAfter=4, **base),
        "bullet": ParagraphStyle("bullet", leftIndent=9, firstLineIndent=-7, spaceAfter=3, **base),
    }


def _inline(text: str) -> str:
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)", r'<link href="\2" color="#184C70">\1</link>', text)


def export_pdf(markdown: str, destination: Path, title: str) -> Path:
    _register_fonts()
    styles = _styles()
    story = []
    for line in markdown.splitlines():
        if not line.strip():
            continue
        kind, text = "body", line
        if line.startswith("## "):
            kind, text = "section", line[3:]
        elif line.startswith("# "):
            kind, text = "name", line[2:]
        elif line.startswith("- "):
            kind = "bullet"
        story.append(Paragraph(_inline(text), styles[kind]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=30,
                      bottomMargin=30, title=title, author=title).build(story)
    return destination
