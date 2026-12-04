import io
from datetime import datetime, timezone
from fpdf import FPDF

def sanitize_pdf_text(text: str) -> str:
    """Sanitizes text for standard core PDF fonts (latin-1 compatible)."""
    if not text:
        return ""
    replacements = {
        "•": "-",
        "—": "--",
        "–": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "²": "2",
        "³": "3",
        "µ": "u",
        "±": "+/-",
        "≥": ">=",
        "≤": "<=",
        "°": " deg"
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")

class MedicalReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 15)
        self.set_text_color(24, 43, 73)
        self.cell(0, 8, sanitize_pdf_text("MEDREPORT AI - CLINICAL DIAGNOSTIC CENTER"), align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(100, 116, 139)
        self.cell(0, 5, sanitize_pdf_text("Multimodal Deep Learning & Diagnostic Intelligence System"), align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(203, 213, 225)
        self.set_line_width(0.5)
        self.line(10, 24, 200, 24)
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 8, sanitize_pdf_text(f"MedReport AI Document | Page {self.page_no()}/{{nb}} | Confidential Medical Record"), align="C")

def generate_pdf_report(report_data: dict, patient_data: dict, exam_data: dict) -> bytes:
    """
    Generates a professional hospital diagnostic clinical report PDF.
    """
    pdf = MedicalReportPDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    status = report_data.get("status", "DRAFT").upper()
    is_approved = (status == "APPROVED")

    # Document Status Banner
    if is_approved:
        pdf.set_fill_color(220, 252, 231)  # Soft green
        pdf.set_text_color(22, 101, 52)
        pdf.set_font("Helvetica", "B", 10)
        approved_by = sanitize_pdf_text(str(report_data.get('approved_by', 'PHYSICIAN')))
        pdf.cell(0, 7, f"STATUS: APPROVED CLINICAL REPORT | SIGNED BY {approved_by}", align="C", fill=True, new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_fill_color(254, 243, 199)  # Soft amber
        pdf.set_text_color(146, 64, 14)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, "STATUS: PRELIMINARY AI DRAFT -- PENDING ATTENDING PHYSICIAN APPROVAL", align="C", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Demographics Table
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(226, 232, 240)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(30, 41, 59)
    
    col1, col2 = 95, 95
    p_name = sanitize_pdf_text(str(patient_data.get('full_name', 'N/A')))
    p_mrn = sanitize_pdf_text(str(patient_data.get('mrn', 'N/A')))
    pdf.cell(col1, 6, f"Patient Name: {p_name}", border=1, fill=True)
    pdf.cell(col2, 6, f"MRN: {p_mrn}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("Helvetica", "", 9)
    p_age = patient_data.get('age', 'N/A')
    p_gender = patient_data.get('gender', 'N/A')
    pdf.cell(col1, 6, f"Age / Gender: {p_age} YRS / {p_gender}", border=1)
    exam_id = str(exam_data.get('id', 'N/A'))[:18]
    pdf.cell(col2, 6, f"Examination ID: {exam_id}...", border=1, new_x="LMARGIN", new_y="NEXT")
    
    ind = sanitize_pdf_text(str(exam_data.get('clinical_indication', 'Clinical evaluation'))[:45])
    pdf.cell(col1, 6, f"Indication: {ind}", border=1)
    pdf.cell(col2, 6, f"Report Date: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Section: Observations
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "1. DIAGNOSTIC OBSERVATIONS", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(51, 65, 85)
    findings = sanitize_pdf_text(str(report_data.get("findings_text", "No observations documented.")))
    pdf.multi_cell(0, 5, findings)
    pdf.ln(3)

    # Section: Multimodal Impression
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "2. MULTIMODAL SYNTHESIS & IMPRESSION", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(51, 65, 85)
    impression = sanitize_pdf_text(str(report_data.get("impression_text", "Impression pending.")))
    pdf.multi_cell(0, 5, impression)
    pdf.ln(3)

    # Section: Recommendations
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "3. RECOMMENDATIONS & CLINICAL FOLLOW-UP", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(51, 65, 85)
    recs = sanitize_pdf_text(str(report_data.get("recommendations_text", "Standard clinical monitoring.")))
    pdf.multi_cell(0, 5, recs)
    pdf.ln(3)

    # Section: Limitations & AI Disclaimer
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(0, 5, "REGULATORY & SYSTEM LIMITATIONS DISCLAIMER", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    limitations = sanitize_pdf_text(str(report_data.get("limitations", "AI draft requires physician verification.")))
    pdf.multi_cell(0, 4, limitations)
    pdf.ln(4)

    # Section: Doctor Sign-Off Block
    pdf.set_draw_color(148, 163, 184)
    pdf.rect(pdf.get_x(), pdf.get_y(), 190, 28)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(95, 6, "ATTENDING PHYSICIAN REVIEW & ELECTRONIC SIGNATURE", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("Helvetica", "", 9)
    if is_approved:
        pdf.cell(95, 5, f"Approved By: {sanitize_pdf_text(str(report_data.get('approved_by', 'Licensed Clinician')))}")
        pdf.cell(95, 5, f"Signed At: {sanitize_pdf_text(str(report_data.get('approved_at', 'Verified')))}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 8)
        notes = sanitize_pdf_text(str(report_data.get('doctor_notes', 'Report approved without modification.')))
        pdf.cell(0, 5, f"Physician Notes: {notes}", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(180, 83, 9)
        pdf.cell(0, 5, "Pending Doctor Electronic Sign-Off. Not an approved legal medical record.", new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
