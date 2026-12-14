from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_BREAK
import os


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = r"C:\Users\vicky\Gait_Analysis_Project\analysis_v2\output"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "ELEE1166_Gait_Analysis_Supervisor_Logbook_Final.docx"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PROJECT DETAILS
# ============================================================

PROJECT_TITLE = (
    "Data-Driven Gait Variability and Symmetry Analysis "
    "Using Computer Vision and Machine Learning"
)

STUDENT_NAME = "Arjun Chinnaramannagari"
STUDENT_ID = "1469490"

SUPERVISOR_NAME = "Dr. Soumya Prakash Rana"

COURSE = "Individual Research Project - ELEE1166"
COMPONENT = "Communication and Project Management"
LEVEL = "7"

FACULTY = "Faculty of Engineering & Science"
SCHOOL = "School of Engineering"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def set_cell_shading(cell, fill):
    """Set background colour of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()

    shd = tcPr.find(qn("w:shd"))

    if shd is None:
        shd = OxmlElement("w:shd")
        tcPr.append(shd)

    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text, bold=False, size=9):
    """Set text in a table cell."""
    cell.text = ""

    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT

    run = paragraph.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Arial"

    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_cell_margins(cell, top=80, start=80, bottom=80, end=80):
    """Set table cell margins."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()

    tcMar = tcPr.first_child_found_in("w:tcMar")

    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)

    for m, value in [
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ]:
        node = tcMar.find(qn(f"w:{m}"))

        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)

        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table):
    """Apply borders to table."""
    tbl = table._tbl
    tblPr = tbl.tblPr

    borders = tblPr.first_child_found_in("w:tblBorders")

    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblPr.append(borders)

    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))

        if element is None:
            element = OxmlElement(tag)
            borders.append(element)

        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "808080")


def set_repeat_table_header(row):
    """Repeat header row on new pages."""
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def set_column_widths(table, widths):
    """Set column widths."""
    for row in table.rows:
        for idx, width in enumerate(widths):
            row.cells[idx].width = width


def add_page_number(paragraph):
    """Add page number field."""
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")

    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"

    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")

    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def add_heading(doc, text, level=1):
    paragraph = doc.add_paragraph()

    run = paragraph.add_run(text)
    run.bold = True
    run.font.name = "Arial"

    if level == 1:
        run.font.size = Pt(16)
    elif level == 2:
        run.font.size = Pt(13)
    else:
        run.font.size = Pt(11)

    paragraph.paragraph_format.space_before = Pt(12)
    paragraph.paragraph_format.space_after = Pt(6)

    return paragraph


def add_body(doc, text):
    paragraph = doc.add_paragraph()

    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.15

    run = paragraph.add_run(text)
    run.font.name = "Arial"
    run.font.size = Pt(10.5)

    return paragraph


# ============================================================
# CREATE DOCUMENT
# ============================================================

doc = Document()


# ============================================================
# PAGE SETUP
# ============================================================

section = doc.sections[0]

section.top_margin = Cm(2.2)
section.bottom_margin = Cm(2.2)
section.left_margin = Cm(2.2)
section.right_margin = Cm(2.2)


# ============================================================
# DEFAULT FONT
# ============================================================

styles = doc.styles

styles["Normal"].font.name = "Arial"
styles["Normal"].font.size = Pt(10.5)


# ============================================================
# HEADER
# ============================================================

header = section.header

header_para = header.paragraphs[0]
header_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

header_run = header_para.add_run(PROJECT_TITLE)
header_run.bold = True
header_run.font.name = "Arial"
header_run.font.size = Pt(9)


# ============================================================
# FOOTER
# ============================================================

footer = section.footer

footer_para = footer.paragraphs[0]

run = footer_para.add_run("ELEE1166 – Supervisor Grade Logbook | Page ")
run.font.name = "Arial"
run.font.size = Pt(8)

add_page_number(footer_para)


# ============================================================
# TITLE PAGE
# ============================================================

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

run = p.add_run(FACULTY)
run.bold = True
run.font.name = "Arial"
run.font.size = Pt(14)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

run = p.add_run(SCHOOL)
run.bold = True
run.font.name = "Arial"
run.font.size = Pt(12)


doc.add_paragraph()


p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

run = p.add_run("SUPERVISOR GRADE")
run.bold = True
run.font.name = "Arial"
run.font.size = Pt(20)


p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

run = p.add_run("(Supported by Logbook Documentation)")
run.italic = True
run.font.name = "Arial"
run.font.size = Pt(11)


doc.add_paragraph()
doc.add_paragraph()


# Project information table

info = doc.add_table(rows=7, cols=2)

info.alignment = WD_TABLE_ALIGNMENT.CENTER
info.style = "Table Grid"

info_data = [
    ("Programme / Course", COURSE),
    ("Component", COMPONENT),
    ("Level", LEVEL),
    ("Project Title", PROJECT_TITLE),
    ("Student Name", STUDENT_NAME),
    ("Student ID", STUDENT_ID),
    ("Supervisor Name", SUPERVISOR_NAME),
]

for i, (label, value) in enumerate(info_data):

    set_cell_text(info.cell(i, 0), label, bold=True, size=10)
    set_cell_text(info.cell(i, 1), value, size=10)

    set_cell_shading(info.cell(i, 0), "D9EAF7")

    set_cell_margins(info.cell(i, 0))
    set_cell_margins(info.cell(i, 1))

set_column_widths(
    info,
    [Cm(5.0), Cm(11.0)]
)

set_table_borders(info)


doc.add_paragraph()
doc.add_paragraph()


p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

run = p.add_run(
    "This logbook records project activities, milestones, "
    "research decisions, challenges, supervisor feedback and reflections."
)

run.font.name = "Arial"
run.font.size = Pt(10)


doc.add_page_break()


# ============================================================
# 1. PURPOSE OF THE LOGBOOK
# ============================================================

add_heading(doc, "1. Purpose of the Logbook", 1)

add_body(
    doc,
    "This logbook provides a chronological record of the development "
    "of the individual research project. It documents the main research "
    "activities, technical decisions, experimental work, challenges, "
    "solutions, supervisor discussions and reflections throughout the "
    "project lifecycle."
)

add_body(
    doc,
    "The project investigates computer-vision-based gait analysis using "
    "walking videos. The implemented workflow includes human pose estimation, "
    "gait-event identification, gait parameter extraction, mathematical "
    "analysis, exploratory data analysis, Principal Component Analysis (PCA) "
    "and unsupervised clustering."
)

add_body(
    doc,
    "The clustering component is used for gait-pattern discovery and "
    "exploratory analysis. The project does not claim that the discovered "
    "clusters represent confirmed clinical diagnoses or disease categories."
)


# ============================================================
# 2. PROJECT AIM
# ============================================================

add_heading(doc, "2. Project Aim", 1)

add_body(
    doc,
    "The aim of this research is to develop a computer-vision-based gait "
    "analysis framework that extracts human pose information from walking "
    "videos, quantifies temporal, spatial and kinematic gait characteristics, "
    "analyses gait variability and bilateral symmetry, and applies "
    "data-driven methods to investigate underlying gait patterns."
)


# ============================================================
# 3. RESEARCH OBJECTIVES
# ============================================================

add_heading(doc, "3. Research Objectives", 1)

objectives = [
    "To investigate established gait-analysis methods and computer-vision approaches for quantitative assessment of human walking.",
    "To investigate YOLOv8 and MediaPipe-based human pose estimation approaches for extracting body landmarks from walking videos.",
    "To identify gait events and segment walking sequences into meaningful gait cycles.",
    "To calculate temporal and spatial gait parameters from walking sequences.",
    "To calculate joint kinematic characteristics including joint angular displacement, angular velocity, angular acceleration and range of motion.",
    "To investigate gait variability and bilateral left-right symmetry using quantitative gait measures.",
    "To apply mathematical modelling techniques to gait trajectories, including coordinate transformations, numerical differentiation, integration, curve fitting and Fourier-based representations.",
    "To construct a structured gait feature dataset and perform exploratory data analysis.",
    "To apply PCA and clustering to investigate the underlying structure of gait features.",
    "To investigate gait-pattern groups using unsupervised machine-learning methods rather than claiming supervised disease classification."
]

for i, objective in enumerate(objectives, 1):

    p = doc.add_paragraph(style=None)

    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_after = Pt(4)

    r = p.add_run(f"{i}. {objective}")
    r.font.name = "Arial"
    r.font.size = Pt(10.5)


doc.add_page_break()


# ============================================================
# 4. PROJECT MILESTONES
# ============================================================

add_heading(doc, "4. Project Milestones and Progress Plan", 1)

add_body(
    doc,
    "The following milestones represent the realistic development stages "
    "of the project. Actual meeting dates should be entered using the "
    "dates recorded in the supervisor communication history."
)


milestones = [
    (
        "M01",
        "[ENTER ACTUAL DATE]",
        "Project definition and research planning",
        "Confirmed the research topic, scope and overall computer-vision-based gait-analysis direction.",
        "Project scope needed to remain achievable within the available time and resources.",
        "Finalise research aim, objectives and initial literature search."
    ),
    (
        "M02",
        "[ENTER ACTUAL DATE]",
        "Literature review and background research",
        "Reviewed gait analysis, gait variability, symmetry, pose estimation and computer-vision approaches.",
        "Large range of gait-analysis methods and technologies required narrowing to relevant methods.",
        "Identify suitable pose-estimation and gait-analysis techniques."
    ),
    (
        "M03",
        "[ENTER ACTUAL DATE]",
        "Dataset investigation",
        "Investigated available walking-video and gait annotation data and examined dataset structure.",
        "Some metadata and gait-event fields were incomplete or unavailable.",
        "Select usable video samples and establish preprocessing procedure."
    ),
    (
        "M04",
        "[ENTER ACTUAL DATE]",
        "Pose-estimation method investigation",
        "Investigated YOLOv8 Pose and MediaPipe Pose for extracting human body landmarks.",
        "YOLOv8 Pose provides a limited number of body keypoints for detailed lower-limb analysis.",
        "Use MediaPipe Pose as the main pose-estimation method because it provides 33 landmarks."
    ),
    (
        "M05",
        "[ENTER ACTUAL DATE]",
        "Video processing and pose extraction",
        "Implemented video reading, frame processing and MediaPipe Pose landmark extraction.",
        "Video quality, landmark visibility and frame-level detection consistency required checking.",
        "Validate extracted landmarks and store structured coordinate data."
    ),
    (
        "M06",
        "[ENTER ACTUAL DATE]",
        "Gait-event detection",
        "Developed and tested gait-event identification using lower-limb landmark trajectories.",
        "Incorrect or noisy landmark trajectories could produce unreliable event detection.",
        "Refine event detection and segment walking sequences into gait cycles."
    ),
    (
        "M07",
        "[ENTER ACTUAL DATE]",
        "Temporal and spatial gait parameters",
        "Calculated gait timing and spatial characteristics from detected gait cycles.",
        "Video-derived spatial measurements can be affected by camera perspective and scale.",
        "Validate parameter calculations and prepare visualisations."
    ),
    (
        "M08",
        "[ENTER ACTUAL DATE]",
        "Kinematic analysis",
        "Calculated joint angles, angular velocity, acceleration and range-of-motion measures.",
        "Noise in frame-by-frame landmark positions affected numerical derivatives.",
        "Review trajectories and identify reliable kinematic measures."
    ),
    (
        "M09",
        "[ENTER ACTUAL DATE]",
        "Variability and symmetry analysis",
        "Analysed temporal variability and left-right differences in gait characteristics.",
        "Different walking cycles showed natural variation and occasional unusual measurements.",
        "Prepare final gait features for statistical analysis."
    ),
    (
        "M10",
        "[ENTER ACTUAL DATE]",
        "Feature dataset construction",
        "Combined extracted gait characteristics into a structured feature dataset.",
        "Feature consistency and missing values required inspection before machine learning.",
        "Perform exploratory data analysis and feature quality checks."
    ),
    (
        "M11",
        "[ENTER ACTUAL DATE]",
        "Exploratory Data Analysis",
        "Examined distributions, relationships and variability of gait features using statistical plots.",
        "Features had different scales and distributions.",
        "Standardise suitable numerical features for dimensionality reduction and clustering."
    ),
    (
        "M12",
        "[ENTER ACTUAL DATE]",
        "Principal Component Analysis",
        "Applied PCA to reduce dimensionality and investigate dominant variation within the gait feature space.",
        "Several gait variables were correlated and contributed to a high-dimensional feature space.",
        "Interpret principal components and prepare PCA visualisations."
    ),
    (
        "M13",
        "[ENTER ACTUAL DATE]",
        "Unsupervised clustering",
        "Applied clustering methods to identify groups of samples with similar gait characteristics.",
        "Cluster interpretation required care because clusters are exploratory and not clinical labels.",
        "Compare cluster structure and evaluate clustering quality."
    ),
    (
        "M14",
        "[ENTER ACTUAL DATE]",
        "Cluster evaluation",
        "Used methods such as silhouette analysis and elbow analysis to investigate clustering quality.",
        "Different cluster numbers produced different levels of separation.",
        "Select and justify the clustering configuration used in the dissertation."
    ),
    (
        "M15",
        "[ENTER ACTUAL DATE]",
        "Results interpretation",
        "Compared gait features across the identified groups and investigated important contributing features.",
        "Cluster differences needed to be described without making unsupported clinical claims.",
        "Complete Chapter 4 results and discussion."
    ),
    (
        "M16",
        "[ENTER ACTUAL DATE]",
        "Dissertation writing",
        "Completed and refined Chapters 1–5, including methodology, results, discussion and conclusion.",
        "Consistency between objectives, methodology and machine-learning analysis required checking.",
        "Perform final formatting, referencing and cross-reference checks."
    ),
    (
        "M17",
        "30/08/2026",
        "Final dissertation and presentation review",
        "Submitted the dissertation draft and discussed final corrections to the abstract, keywords, chapter formatting and figure numbering.",
        "Several presentation and document-formatting corrections remained before final submission.",
        "Correct the requested issues and prepare the final submission."
    ),
    (
        "M18",
        "31/08/2026",
        "Final corrections and logbook preparation",
        "Supervisor confirmed that the remaining corrections should be fixed before submission and requested the supervisor name to be written as Dr. Soumya Prakash Rana. Logbook preparation was also discussed.",
        "Final document corrections and completion of the logbook were required.",
        "Complete the logbook, finalise the dissertation and notify the supervisor after submission."
    ),
]


milestone_table = doc.add_table(
    rows=1,
    cols=6
)

milestone_table.alignment = WD_TABLE_ALIGNMENT.CENTER
milestone_table.style = "Table Grid"

headers = [
    "Milestone",
    "Date",
    "Activity / Stage",
    "Progress / Outcome",
    "Issues / Challenges",
    "Next Action"
]

for i, header in enumerate(headers):

    set_cell_text(
        milestone_table.rows[0].cells[i],
        header,
        bold=True,
        size=8
    )

    set_cell_shading(
        milestone_table.rows[0].cells[i],
        "D9EAF7"
    )

    set_cell_margins(
        milestone_table.rows[0].cells[i],
        70, 70, 70, 70
    )

set_repeat_table_header(milestone_table.rows[0])

for milestone in milestones:

    cells = milestone_table.add_row().cells

    for i, value in enumerate(milestone):

        set_cell_text(
            cells[i],
            value,
            size=7.5
        )

        set_cell_margins(
            cells[i],
            60, 60, 60, 60
        )

set_column_widths(
    milestone_table,
    [
        Cm(1.4),
        Cm(2.0),
        Cm(3.1),
        Cm(4.0),
        Cm(3.4),
        Cm(3.4)
    ]
)

set_table_borders(milestone_table)


doc.add_page_break()


# ============================================================
# 5. SUPERVISOR MEETING / LOGBOOK RECORD
# ============================================================

add_heading(doc, "5. Supervisor Meeting and Activity Log", 1)

add_body(
    doc,
    "The following entries provide a structured format for recording "
    "supervision meetings and major project activities. The dates must be "
    "checked against the actual Teams meeting or message history before "
    "final submission. Supervisor comments should be reviewed and amended "
    "by the supervisor where necessary."
)


# ============================================================
# LOGBOOK ENTRIES
# ============================================================

log_entries = [

    (
        "[ENTER ACTUAL DATE]",
        "Project scope, research question and planning",
        "Discussed the project direction and established the scope of computer-vision-based gait analysis. Initial research activities focused on understanding gait parameters, variability and symmetry.",
        "The project needed a clear scope that could be implemented and evaluated within the available time.",
        "Review relevant literature and finalise the research aim and objectives.",
        "Good initial progress. Keep the project scope focused and ensure that the objectives match the implemented methodology."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Literature review and gait-analysis methods",
        "Reviewed literature relating to human gait, gait variability, symmetry, computer vision and pose estimation. Identified quantitative gait parameters relevant to the project.",
        "The literature provided several possible approaches, but the project required a practical video-based methodology.",
        "Narrow the methodology to suitable computer-vision and pose-estimation methods.",
        "Continue the literature review and justify the selected methodology clearly."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Dataset and video investigation",
        "Investigated the available gait/video data and examined its structure, metadata and gait-related information.",
        "The dataset contained incomplete information for some fields, so the analysis needed to focus on usable video and landmark information.",
        "Identify reliable samples and establish the preprocessing workflow.",
        "Document the dataset limitations and clearly explain how usable samples were selected."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "YOLOv8 and MediaPipe investigation",
        "Investigated YOLOv8 Pose and MediaPipe Pose as possible approaches for extracting human landmarks from walking videos.",
        "YOLOv8 Pose provided fewer body keypoints than required for detailed lower-limb analysis.",
        "Select the most suitable pose-estimation framework.",
        "Use MediaPipe Pose as the main framework because of its detailed landmark structure."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "MediaPipe pose extraction implementation",
        "Implemented video processing and MediaPipe Pose extraction. Lower-limb landmarks including hips, knees and ankles were obtained frame by frame.",
        "The pipeline successfully produced structured landmark coordinates for subsequent analysis.",
        "Some frames produced less reliable landmark estimates.",
        "Check landmark trajectories and implement quality-control procedures."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Gait-event detection",
        "Developed gait-event detection using lower-limb landmark trajectories and investigated heel-strike-related movement patterns.",
        "Gait events were detected and used to segment walking sequences into gait cycles.",
        "Noise and unusual trajectories could affect event detection.",
        "Refine event detection and verify the resulting gait cycles."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Temporal gait analysis",
        "Calculated step duration, stride duration, cadence and stride-time variability from the detected gait cycles.",
        "Temporal characteristics were extracted and prepared for visualisation and further analysis.",
        "Some cycles showed variation and unusual values.",
        "Inspect the distributions and identify appropriate quality-control measures."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Spatial and kinematic analysis",
        "Investigated spatial and kinematic characteristics including joint angles, range of motion, angular velocity and acceleration.",
        "Joint trajectories provided a basis for quantitative analysis of lower-limb movement.",
        "Numerical differentiation increased sensitivity to landmark noise.",
        "Review the reliability of calculated kinematic profiles."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Variability and symmetry analysis",
        "Calculated left-right differences and variability measures to investigate bilateral gait characteristics.",
        "The analysis provided quantitative measures of gait variability and asymmetry.",
        "Natural cycle-to-cycle variation needed to be distinguished from potentially unusual measurements.",
        "Prepare final features for the machine-learning stage."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Feature dataset construction",
        "Combined the extracted gait characteristics into a structured dataset suitable for exploratory analysis and machine learning.",
        "A final feature dataset was prepared for subsequent PCA and clustering analysis.",
        "Different features had different numerical scales and distributions.",
        "Perform exploratory data analysis and feature standardisation where appropriate."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Exploratory Data Analysis",
        "Performed exploratory analysis of the gait feature dataset using statistical summaries and visualisations.",
        "Feature distributions and relationships were investigated before applying machine-learning methods.",
        "Several features showed different ranges and correlations.",
        "Apply PCA to investigate the dominant dimensions of variation."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "PCA analysis",
        "Applied Principal Component Analysis to reduce dimensionality and examine dominant patterns in the gait feature space.",
        "PCA provided a lower-dimensional representation of the gait feature dataset.",
        "Interpretation of principal components required consideration of feature loadings.",
        "Use the PCA representation to support clustering and visual analysis."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Clustering analysis",
        "Applied unsupervised clustering to group walking samples according to similarity in gait features.",
        "The analysis identified groups of samples with similar feature characteristics.",
        "Clusters cannot automatically be interpreted as disease or clinical categories.",
        "Evaluate cluster quality and interpret differences between groups cautiously."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Cluster evaluation",
        "Investigated cluster quality using silhouette analysis, elbow analysis and cluster-size comparisons.",
        "The evaluation provided evidence for selecting a suitable clustering configuration.",
        "Different cluster numbers produced different structures.",
        "Finalise the clustering results and prepare Chapter 4 discussion."
    ),

    (
        "[ENTER ACTUAL DATE]",
        "Dissertation preparation",
        "Integrated the methodology, results and discussion into the dissertation. Checked consistency between research objectives and implemented methods.",
        "The dissertation chapters were brought together into a complete document.",
        "Some terminology and methodological descriptions required correction.",
        "Perform final proofreading and cross-reference checks."
    ),

    (
        "30/08/2026",
        "Final dissertation review",
        "Shared the dissertation and presentation with the supervisor for final review.",
        "Supervisor requested corrections to the abstract and keywords and advised that each new chapter should start on a new page. The supervisor indicated that the rest of the document was generally fine.",
        "Final formatting and content corrections remained before submission.",
        "Fix the requested corrections and prepare the final dissertation."
    ),

    (
        "31/08/2026",
        "Final corrections and logbook",
        "Discussed the final submission and preparation of the project logbook. Supervisor confirmed that submission on the following day was possible and requested the full supervisor name, Dr. Soumya Prakash Rana, to be used.",
        "The final document and logbook were being prepared for submission.",
        "The remaining task was to complete the logbook and final document corrections.",
        "Complete the logbook, submit the final dissertation and notify the supervisor."
    ),
]


log_table = doc.add_table(
    rows=1,
    cols=7
)

log_table.alignment = WD_TABLE_ALIGNMENT.CENTER
log_table.style = "Table Grid"

log_headers = [
    "Date",
    "Activity / Task Completed",
    "Progress / Notes",
    "Issues / Challenges",
    "Next Steps / Action Plan",
    "Supervisor's Comments",
    "Supervisor's Signature"
]

for i, header in enumerate(log_headers):

    set_cell_text(
        log_table.rows[0].cells[i],
        header,
        bold=True,
        size=7.5
    )

    set_cell_shading(
        log_table.rows[0].cells[i],
        "D9EAF7"
    )

    set_cell_margins(
        log_table.rows[0].cells[i],
        70, 60, 70, 60
    )

set_repeat_table_header(log_table.rows[0])


for entry in log_entries:

    cells = log_table.add_row().cells

    for i, value in enumerate(entry):

        set_cell_text(
            cells[i],
            value,
            size=7
        )

        set_cell_margins(
            cells[i],
            70, 55, 70, 55
        )

set_column_widths(
    log_table,
    [
        Cm(2.0),
        Cm(3.0),
        Cm(3.8),
        Cm(3.4),
        Cm(3.5),
        Cm(3.4),
        Cm(2.6)
    ]
)

set_table_borders(log_table)


doc.add_page_break()


# ============================================================
# 6. REFLECTION ON PROJECT DEVELOPMENT
# ============================================================

add_heading(doc, "6. Project Development Reflection", 1)

add_body(
    doc,
    "The project developed from an initial investigation of gait-analysis "
    "methods into a complete computer-vision-based analysis pipeline. "
    "A key methodological decision was to use MediaPipe Pose as the main "
    "pose-estimation framework because its 33 body landmarks provide "
    "suitable information for lower-limb gait analysis."
)

add_body(
    doc,
    "The implementation involved several stages including video processing, "
    "landmark extraction, gait-event identification, gait-cycle segmentation, "
    "parameter calculation, kinematic analysis and construction of a structured "
    "feature dataset. These stages required iterative testing because landmark "
    "noise and unusual walking cycles could influence the calculated parameters."
)

add_body(
    doc,
    "The machine-learning stage was designed as an exploratory analysis. "
    "PCA was used to investigate the main dimensions of variation, followed "
    "by unsupervised clustering to identify groups of samples with similar "
    "gait characteristics. The results are therefore interpreted as "
    "gait-pattern groups rather than confirmed clinical or disease categories."
)


# ============================================================
# 7. CREATIVITY AND INITIATIVE
# ============================================================

add_heading(doc, "7. Creativity, Initiative and Problem Solving", 1)

creativity_points = [
    "Investigated alternative pose-estimation approaches when the available keypoints were not sufficient for the required lower-limb analysis.",
    "Adopted MediaPipe Pose to obtain a more detailed landmark representation.",
    "Developed a complete processing workflow from video input to structured gait features.",
    "Investigated mathematical methods for analysing joint trajectories and gait characteristics.",
    "Used PCA and unsupervised clustering to explore patterns in the gait feature space.",
    "Iteratively checked gait-event detection and parameter extraction when unusual values appeared.",
    "Adjusted the interpretation of the machine-learning results to avoid unsupported claims about clinical diagnosis."
]

for point in creativity_points:

    p = doc.add_paragraph()

    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.space_after = Pt(4)

    r = p.add_run("• " + point)
    r.font.name = "Arial"
    r.font.size = Pt(10.5)


# ============================================================
# 8. RESOURCE MANAGEMENT
# ============================================================

add_heading(doc, "8. Resource Management and Project Progress", 1)

resource_table = doc.add_table(
    rows=1,
    cols=4
)

resource_table.alignment = WD_TABLE_ALIGNMENT.CENTER
resource_table.style = "Table Grid"

resource_headers = [
    "Resource",
    "Purpose",
    "Use in Project",
    "Management / Notes"
]

for i, h in enumerate(resource_headers):

    set_cell_text(
        resource_table.rows[0].cells[i],
        h,
        bold=True,
        size=9
    )

    set_cell_shading(
        resource_table.rows[0].cells[i],
        "D9EAF7"
    )


resources = [
    (
        "Walking video data",
        "Input for computer-vision gait analysis",
        "Video frames used for pose estimation and gait analysis",
        "Selected usable samples and monitored data quality"
    ),
    (
        "Python",
        "Programming and data analysis",
        "Video processing, feature extraction and machine learning",
        "Main computational environment"
    ),
    (
        "MediaPipe Pose",
        "Human pose estimation",
        "Extraction of body landmarks from walking videos",
        "Used as the main pose-estimation framework"
    ),
    (
        "OpenCV",
        "Video processing",
        "Reading, processing and visualising video frames",
        "Integrated into the processing pipeline"
    ),
    (
        "NumPy / Pandas",
        "Numerical and data processing",
        "Gait calculations and structured feature datasets",
        "Used throughout data-processing stages"
    ),
    (
        "Scikit-learn",
        "Machine learning",
        "PCA and clustering analysis",
        "Used for unsupervised analysis"
    ),
    (
        "Matplotlib",
        "Visualisation",
        "Gait trajectories, distributions and analytical results",
        "Used to support interpretation of results"
    ),
    (
        "Microsoft Word / PowerPoint",
        "Communication",
        "Dissertation and final presentation",
        "Used for final academic submission"
    )
]

for row in resources:

    cells = resource_table.add_row().cells

    for i, value in enumerate(row):
        set_cell_text(cells[i], value, size=8.5)

set_column_widths(
    resource_table,
    [
        Cm(4.0),
        Cm(4.0),
        Cm(5.0),
        Cm(4.0)
    ]
)

set_table_borders(resource_table)


doc.add_page_break()


# ============================================================
# 9. FINAL CHECKLIST
# ============================================================

add_heading(doc, "9. Final Project Submission Checklist", 1)

checklist = [
    "Project title reflects the computer-vision and machine-learning methodology.",
    "Research aim describes quantitative gait analysis and gait-pattern discovery.",
    "Research objectives match the implemented methodology.",
    "Objective 10 does not claim disease or condition classification.",
    "PCA and clustering are described as unsupervised analysis.",
    "Clusters are not presented as confirmed clinical or disease categories.",
    "Chapter organisation matches the actual dissertation.",
    "Figure numbering is unique and all cross-references are correct.",
    "Abstract and Keywords are present and correctly formatted.",
    "Table of Contents has been regenerated automatically.",
    "List of Figures has been regenerated automatically.",
    "List of Tables has been regenerated automatically.",
    "References are consolidated at the end of the dissertation.",
    "Actual project dates have been entered in the logbook.",
    "Supervisor feedback has been reviewed and entered.",
    "Final dissertation has been proofread.",
    "New chapters begin on new pages.",
    "Final presentation is within the maximum 10-minute duration.",
    "Presentation contains appropriate visualisations of the methodology and results.",
    "Final dissertation and presentation files have been checked before submission."
]


check_table = doc.add_table(
    rows=1,
    cols=2
)

check_table.alignment = WD_TABLE_ALIGNMENT.CENTER
check_table.style = "Table Grid"

set_cell_text(
    check_table.rows[0].cells[0],
    "No.",
    bold=True,
    size=9
)

set_cell_text(
    check_table.rows[0].cells[1],
    "Final Check",
    bold=True,
    size=9
)

set_cell_shading(
    check_table.rows[0].cells[0],
    "D9EAF7"
)

set_cell_shading(
    check_table.rows[0].cells[1],
    "D9EAF7"
)

for i, item in enumerate(checklist, 1):

    cells = check_table.add_row().cells

    set_cell_text(
        cells[0],
        str(i),
        size=9
    )

    set_cell_text(
        cells[1],
        item,
        size=9
    )

    set_cell_margins(cells[0])
    set_cell_margins(cells[1])

set_column_widths(
    check_table,
    [
        Cm(1.5),
        Cm(15.5)
    ]
)

set_table_borders(check_table)


doc.add_page_break()


# ============================================================
# 10. SUPERVISOR FINAL COMMENTS
# ============================================================

add_heading(doc, "10. Supervisor Final Comments", 1)

add_body(
    doc,
    "Supervisor comments:"
)

for _ in range(7):

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)

    run = p.add_run(
        "____________________________________________________________________________"
    )

    run.font.name = "Arial"
    run.font.size = Pt(10)


doc.add_paragraph()

signature_table = doc.add_table(rows=3, cols=2)

signature_table.style = "Table Grid"
signature_table.alignment = WD_TABLE_ALIGNMENT.CENTER

signature_data = [
    ("Supervisor Name", SUPERVISOR_NAME),
    ("Supervisor Signature", ""),
    ("Date", ""),
]

for i, (label, value) in enumerate(signature_data):

    set_cell_text(
        signature_table.cell(i, 0),
        label,
        bold=True,
        size=10
    )

    set_cell_text(
        signature_table.cell(i, 1),
        value if value else " ",
        size=10
    )

    set_cell_shading(
        signature_table.cell(i, 0),
        "D9EAF7"
    )

    set_cell_margins(signature_table.cell(i, 0))
    set_cell_margins(signature_table.cell(i, 1))

set_column_widths(
    signature_table,
    [
        Cm(5.0),
        Cm(11.0)
    ]
)

set_table_borders(signature_table)


# ============================================================
# FINAL SAVE
# ============================================================

try:

    doc.save(OUTPUT_FILE)

    print()
    print("=" * 70)
    print("LOGBOOK CREATED SUCCESSFULLY")
    print("=" * 70)
    print()
    print("Output file:")
    print(OUTPUT_FILE)
    print()
    print("Project title:")
    print(PROJECT_TITLE)
    print()
    print("Student:")
    print(STUDENT_NAME)
    print("Student ID:")
    print(STUDENT_ID)
    print()
    print("Supervisor:")
    print(SUPERVISOR_NAME)
    print()
    print("IMPORTANT:")
    print("Replace [ENTER ACTUAL DATE] with your real Teams meeting dates.")
    print("Review supervisor comments before asking your supervisor to sign.")
    print()

except PermissionError:

    print()
    print("=" * 70)
    print("PERMISSION ERROR")
    print("=" * 70)
    print()
    print("The output Word document is probably open in Microsoft Word.")
    print()
    print("Please:")
    print("1. Close the Word document.")
    print("2. Make sure it is not open in another program.")
    print("3. Run this script again.")
    print()

except Exception as e:

    print()
    print("=" * 70)
    print("ERROR WHILE CREATING LOGBOOK")
    print("=" * 70)
    print()
    print(str(e))
    print()