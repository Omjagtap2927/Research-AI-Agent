# Copyright (c) 2026 Omkar Mahesh Jahtap (https://github.com/Omjagtap2927)
# SPDX-License-Identifier: MIT

import io
import re
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY


def _clean(text: str) -> str:
    """Strip markdown symbols for PDF rendering."""
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.*?)\*", r"<i>\1</i>", text)
    text = re.sub(r"`(.*?)`", r"<font name='Courier'>\1</font>", text)
    text = re.sub(r"#{1,6}\s*", "", text)
    text = text.replace("&", "&amp;").replace("<b>", "<b>").replace("</b>", "</b>")
    return text


def generate_pdf(topic: str, output_text: str, recipient_name: str, output_format: str) -> bytes:
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=25 * mm,
        bottomMargin=20 * mm,
    )

    # ── Colour palette ──────────────────────────────────────────────────────
    DARK   = colors.HexColor("#0f172a")
    ACCENT = colors.HexColor("#667eea")
    MUTED  = colors.HexColor("#64748b")
    WHITE  = colors.white
    LIGHT  = colors.HexColor("#f1f5f9")

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title", parent=styles["Normal"],
        fontSize=22, leading=28, textColor=WHITE,
        fontName="Helvetica-Bold", alignment=TA_CENTER, spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle", parent=styles["Normal"],
        fontSize=11, leading=16, textColor=colors.HexColor("#a5b4fc"),
        fontName="Helvetica", alignment=TA_CENTER, spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "Meta", parent=styles["Normal"],
        fontSize=9, leading=13, textColor=colors.HexColor("#94a3b8"),
        fontName="Helvetica", alignment=TA_CENTER,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Normal"],
        fontSize=13, leading=18, textColor=ACCENT,
        fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=9.5, leading=15, textColor=DARK,
        fontName="Helvetica", alignment=TA_JUSTIFY, spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=styles["Normal"],
        fontSize=9.5, leading=15, textColor=DARK,
        fontName="Helvetica", leftIndent=12, spaceAfter=4,
        bulletIndent=0,
    )
    footer_style = ParagraphStyle(
        "Footer", parent=styles["Normal"],
        fontSize=8, leading=11, textColor=MUTED,
        fontName="Helvetica", alignment=TA_CENTER,
    )

    story = []

    # ── Header banner (table used as coloured box) ───────────────────────────
    fmt_label = {
        "brief": "Executive Brief",
        "script": "Video Script",
        "paper": "Research Paper",
    }.get(output_format, "Research Report")
    header_data = [[
        Paragraph(f"🔬 Research AI Agent", title_style),
    ]]
    header_table = Table(header_data, colWidths=[170 * mm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DARK),
        ("ROUNDEDCORNERS", [8]),
        ("TOPPADDING",    (0, 0), (-1, -1), 18),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    story.append(header_table)

    sub_data = [[
        Paragraph(topic, subtitle_style),
    ]]
    sub_table = Table(sub_data, colWidths=[170 * mm])
    sub_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DARK),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    story.append(sub_table)

    meta_data = [[
        Paragraph(
            f"{fmt_label} &nbsp;|&nbsp; Prepared for: <b>{recipient_name}</b> &nbsp;|&nbsp; {datetime.now().strftime('%B %d, %Y')}",
            meta_style
        ),
    ]]
    meta_table = Table(meta_data, colWidths=[170 * mm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), DARK),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("ROUNDEDCORNERS", [8]),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # ── Body content ─────────────────────────────────────────────────────────
    for line in output_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 4))
            continue

        if stripped.startswith("## ") or stripped.startswith("# "):
            heading = stripped.lstrip("#").strip()
            story.append(HRFlowable(width="100%", thickness=0.5, color=ACCENT, spaceAfter=4))
            story.append(Paragraph(_clean(heading), h2_style))

        elif stripped.startswith("- ") or stripped.startswith("* "):
            content = stripped[2:]
            story.append(Paragraph(f"• &nbsp;{_clean(content)}", bullet_style))

        elif stripped.startswith("[") and "—" in stripped:
            # Source citation line
            story.append(Paragraph(f"<font color='#667eea'>{_clean(stripped)}</font>", bullet_style))

        else:
            try:
                story.append(Paragraph(_clean(stripped), body_style))
            except Exception:
                story.append(Paragraph(stripped[:200], body_style))

    # ── Footer ───────────────────────────────────────────────────────────────
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", thickness=0.5, color=MUTED))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Generated by Research AI Agent &nbsp;·&nbsp; {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;·&nbsp; All sources cited inline",
        footer_style
    ))

    doc.build(story)
    return buffer.getvalue()
