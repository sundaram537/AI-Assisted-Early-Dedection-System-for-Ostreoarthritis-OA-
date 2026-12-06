
import os
import re
import markdown

from bs4 import BeautifulSoup, NavigableString, Tag

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    HRFlowable
)

# ==========================================================
# 1. PATHS
# ==========================================================

BASE_DIR = os.getcwd()

INPUT_FILE = os.path.join(
    BASE_DIR,
    "results",
    "final_report",
    "KOA_ML_Final_Evaluation_Report.md"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "results",
    "final_report",
    "KOA_ML_Final_Evaluation_Report.pdf"
)

# ==========================================================
# 2. FONT CONFIGURATION
# ==========================================================

FONT_REGULAR = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

regular_font = r"C:\Windows\Fonts\arial.ttf"
bold_font = r"C:\Windows\Fonts\arialbd.ttf"
italic_font = r"C:\Windows\Fonts\ariali.ttf"
bold_italic_font = r"C:\Windows\Fonts\arialbi.ttf"

if os.path.exists(regular_font) and os.path.exists(bold_font):
    pdfmetrics.registerFont(TTFont("Arial", regular_font))
    pdfmetrics.registerFont(TTFont("Arial-Bold", bold_font))

    FONT_REGULAR = "Arial"
    FONT_BOLD = "Arial-Bold"

    if os.path.exists(italic_font):
        pdfmetrics.registerFont(TTFont("Arial-Italic", italic_font))

    if os.path.exists(bold_italic_font):
        pdfmetrics.registerFont(
            TTFont("Arial-BoldItalic", bold_italic_font)
        )

# ==========================================================
# 3. DOCUMENT STYLES
# ==========================================================

styles = getSampleStyleSheet()

styles.add(
    ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName=FONT_BOLD,
        fontSize=21,
        leading=27,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=12
    )
)

styles.add(
    ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontName=FONT_REGULAR,
        fontSize=11,
        leading=16,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#555555"),
        spaceAfter=20
    )
)

styles.add(
    ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName=FONT_BOLD,
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=13,
        spaceAfter=8,
        keepWithNext=True
    )
)

styles.add(
    ParagraphStyle(
        name="SubHeading",
        parent=styles["Heading3"],
        fontName=FONT_BOLD,
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#24527A"),
        spaceBefore=8,
        spaceAfter=5,
        keepWithNext=True
    )
)

styles.add(
    ParagraphStyle(
        name="ReportBody",
        parent=styles["BodyText"],
        fontName=FONT_REGULAR,
        fontSize=9,
        leading=14,
        alignment=TA_LEFT,
        spaceAfter=7
    )
)

styles.add(
    ParagraphStyle(
        name="ReportBullet",
        parent=styles["BodyText"],
        fontName=FONT_REGULAR,
        fontSize=9,
        leading=13,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4
    )
)

styles.add(
    ParagraphStyle(
        name="TableText",
        parent=styles["BodyText"],
        fontName=FONT_REGULAR,
        fontSize=7.5,
        leading=10,
        spaceAfter=2
    )
)

styles.add(
    ParagraphStyle(
        name="TableHeader",
        parent=styles["BodyText"],
        fontName=FONT_BOLD,
        fontSize=7.5,
        leading=10,
        textColor=colors.white,
        spaceAfter=2
    )
)

styles.add(
    ParagraphStyle(
        name="FigureCaption",
        parent=styles["Normal"],
        fontName=FONT_REGULAR,
        fontSize=8,
        leading=11,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#555555"),
        spaceAfter=12
    )
)

# ==========================================================
# 4. INLINE HTML CONVERSION
# ==========================================================

def inline_html(element):

    result = ""

    for child in element.children:

        if isinstance(child, NavigableString):
            text = str(child)

            text = (
                text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

            result += text

        elif isinstance(child, Tag):

            content = inline_html(child)

            if child.name in ["strong", "b"]:
                result += f"<b>{content}</b>"

            elif child.name in ["em", "i"]:
                result += f"<i>{content}</i>"

            elif child.name == "code":
                result += (
                    '<font name="Courier" size="8">'
                    + content
                    + "</font>"
                )

            elif child.name == "br":
                result += "<br/>"

            elif child.name == "a":
                result += content

            else:
                result += content

    return result


# ==========================================================
# 5. MARKDOWN BLOCK CONVERSION
# ==========================================================

def convert_blocks(soup, story):

    for element in soup.children:

        if isinstance(element, NavigableString):
            continue

        if not isinstance(element, Tag):
            continue

        tag = element.name

        if tag == "h1":

            story.append(Spacer(1, 15))

            story.append(
                Paragraph(
                    inline_html(element),
                    styles["ReportTitle"]
                )
            )

        elif tag == "h2":

            story.append(
                Paragraph(
                    inline_html(element),
                    styles["SectionHeading"]
                )
            )

        elif tag in ["h3", "h4", "h5", "h6"]:

            story.append(
                Paragraph(
                    inline_html(element),
                    styles["SubHeading"]
                )
            )

        elif tag == "p":

            story.append(
                Paragraph(
                    inline_html(element),
                    styles["ReportBody"]
                )
            )

        elif tag in ["ul", "ol"]:

            number = 1

            for item in element.find_all("li", recursive=False):

                bullet = (
                    f"{number}."
                    if tag == "ol"
                    else "•"
                )

                story.append(
                    Paragraph(
                        bullet + " " + inline_html(item),
                        styles["ReportBullet"]
                    )
                )

                number += 1

        elif tag == "table":

            rows = []

            for tr in element.find_all("tr"):

                cells = []

                for cell in tr.find_all(["th", "td"]):

                    cell_style = (
                        styles["TableHeader"]
                        if cell.name == "th"
                        else styles["TableText"]
                    )

                    cells.append(
                        Paragraph(
                            inline_html(cell),
                            cell_style
                        )
                    )

                rows.append(cells)

            if rows:

                column_count = max(len(row) for row in rows)

                page_width = A4[0] - 36 * mm
                column_width = page_width / column_count

                table = Table(
                    rows,
                    colWidths=[column_width] * column_count,
                    repeatRows=1,
                    hAlign="LEFT"
                )

                table.setStyle(
                    TableStyle([
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, 0),
                            colors.HexColor("#17365D")
                        ),
                        (
                            "TEXTCOLOR",
                            (0, 0),
                            (-1, 0),
                            colors.white
                        ),
                        (
                            "GRID",
                            (0, 0),
                            (-1, -1),
                            0.4,
                            colors.HexColor("#B7C9D6")
                        ),
                        (
                            "VALIGN",
                            (0, 0),
                            (-1, -1),
                            "MIDDLE"
                        ),
                        (
                            "LEFTPADDING",
                            (0, 0),
                            (-1, -1),
                            5
                        ),
                        (
                            "RIGHTPADDING",
                            (0, 0),
                            (-1, -1),
                            5
                        ),
                        (
                            "TOPPADDING",
                            (0, 0),
                            (-1, -1),
                            5
                        ),
                        (
                            "BOTTOMPADDING",
                            (0, 0),
                            (-1, -1),
                            5
                        ),
                        (
                            "ROWBACKGROUNDS",
                            (0, 1),
                            (-1, -1),
                            [
                                colors.white,
                                colors.HexColor("#F2F6FA")
                            ]
                        )
                    ])
                )

                story.append(table)
                story.append(Spacer(1, 8))

        elif tag == "hr":

            story.append(
                HRFlowable(
                    width="100%",
                    color=colors.HexColor("#B7C9D6"),
                    thickness=0.7,
                    spaceBefore=6,
                    spaceAfter=8
                )
            )

        elif tag == "pre":

            story.append(
                Paragraph(
                    inline_html(element),
                    styles["ReportBody"]
                )
            )

# ==========================================================
# 6. SELECTED PROJECT GRAPHS
# ==========================================================

figures = [
    (
        "results/eda/severity_distribution.png",
        "Figure 1. Distribution of severity categories."
    ),
    (
        "results/eda/detection_rate_by_severity.png",
        "Figure 2. Frame detection rate across severity categories."
    ),
    (
        "results/eda/joint_visibility_heatmap.png",
        "Figure 3. Joint visibility comparison."
    ),
    (
        "results/model_visualization/model_comparison.png",
        "Figure 4. Comparison of machine learning models."
    ),
    (
        "results/model_training/confusion_matrix.png",
        "Figure 5. Baseline model confusion matrix."
    ),
    (
        "results/feature_importance/overall_feature_importance.png",
        "Figure 6. Logistic Regression feature importance."
    ),
    (
        "results/shap_analysis/overall_shap_importance.png",
        "Figure 7. Overall SHAP feature importance."
    ),
    (
        "results/error_analysis/class_wise_error_rate.png",
        "Figure 8. Classification error rate by severity."
    ),
    (
        "results/probability_based_evaluation/participant_confusion_matrix.png",
        "Figure 9. Probability-based participant confusion matrix."
    )
]

# ==========================================================
# 7. PAGE HEADER AND FOOTER
# ==========================================================

def add_page_number(canvas, doc):

    canvas.saveState()

    width, height = A4

    canvas.setStrokeColor(
        colors.HexColor("#B7C9D6")
    )

    canvas.line(
        18 * mm,
        15 * mm,
        width - 18 * mm,
        15 * mm
    )

    canvas.setFont(FONT_REGULAR, 8)

    canvas.setFillColor(
        colors.HexColor("#555555")
    )

    canvas.drawString(
        18 * mm,
        10 * mm,
        "KOA Machine Learning - Final Evaluation Report"
    )

    canvas.drawRightString(
        width - 18 * mm,
        10 * mm,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# ==========================================================
# 8. GENERATE PDF
# ==========================================================

def main():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Markdown report not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        markdown_text = file.read()

    html = markdown.markdown(
        markdown_text,
        extensions=[
            "tables",
            "fenced_code",
            "sane_lists"
        ]
    )

    soup = BeautifulSoup(html, "html.parser")

    document = SimpleDocTemplate(
        OUTPUT_FILE,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
        title="KOA Machine Learning Final Evaluation Report",
        author="Machine Learning Project"
    )

    story = []

    # Main report content
    convert_blocks(soup, story)

    # Appendix containing project graphs
    story.append(PageBreak())

    story.append(
        Paragraph(
            "Appendix: Project Visualizations",
            styles["SectionHeading"]
        )
    )

    story.append(
        Paragraph(
            "Selected graphs generated during exploratory "
            "data analysis, model evaluation, and explainability.",
            styles["ReportBody"]
        )
    )

    for image_path, caption in figures:

        full_path = os.path.join(BASE_DIR, image_path)

        if not os.path.exists(full_path):
            print("Skipping missing image:", image_path)
            continue

        story.append(Spacer(1, 8))

        img = Image(full_path)

        max_width = A4[0] - 45 * mm
        max_height = 175 * mm

        scale = min(
            max_width / img.imageWidth,
            max_height / img.imageHeight,
            1
        )

        img.drawWidth = img.imageWidth * scale
        img.drawHeight = img.imageHeight * scale

        img.hAlign = "CENTER"

        story.append(img)

        story.append(
            Paragraph(
                caption,
                styles["FigureCaption"]
            )
        )

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    print("\n========== PDF GENERATION COMPLETED ==========")
    print("PDF created successfully:")
    print(OUTPUT_FILE)
    print("PDF size:", os.path.getsize(OUTPUT_FILE), "bytes")


if __name__ == "__main__":
    main()
