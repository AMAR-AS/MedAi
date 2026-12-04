import io
import pytest
from fpdf import FPDF
from backend.app.services.lab_service import analyze_lab_report

@pytest.fixture
def sample_cbc_pdf_bytes():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "METROPOLITAN CLINICAL LABORATORY", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, "Patient: Eleanor Vance | MRN: MRN-2026-001 | Date: 2026-11-06", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, "Specimen: Venous Blood | Panel: Complete Blood Count & Chemistry", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(60, 8, "Test Parameter")
    pdf.cell(35, 8, "Result")
    pdf.cell(35, 8, "Reference Range")
    pdf.cell(30, 8, "Units", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("Helvetica", "", 10)
    # Elevated WBC (infection)
    pdf.cell(60, 7, "White Blood Cells (WBC)")
    pdf.cell(35, 7, "15.4")
    pdf.cell(35, 7, "4.5 - 11.0")
    pdf.cell(30, 7, "10^3/uL", new_x="LMARGIN", new_y="NEXT")

    # High C-Reactive Protein (acute phase reactant)
    pdf.cell(60, 7, "C-Reactive Protein (CRP)")
    pdf.cell(35, 7, "48.2")
    pdf.cell(35, 7, "0.0 - 5.0")
    pdf.cell(30, 7, "mg/L", new_x="LMARGIN", new_y="NEXT")

    # Normal Hemoglobin
    pdf.cell(60, 7, "Hemoglobin (Hb)")
    pdf.cell(35, 7, "13.8")
    pdf.cell(35, 7, "12.0 - 16.0")
    pdf.cell(30, 7, "g/dL", new_x="LMARGIN", new_y="NEXT")

    # Normal Platelets
    pdf.cell(60, 7, "Platelets")
    pdf.cell(35, 7, "280")
    pdf.cell(35, 7, "150 - 450")
    pdf.cell(30, 7, "10^3/uL", new_x="LMARGIN", new_y="NEXT")

    # High Fasting Glucose
    pdf.cell(60, 7, "Fasting Blood Glucose")
    pdf.cell(35, 7, "142")
    pdf.cell(35, 7, "70 - 99")
    pdf.cell(30, 7, "mg/dL", new_x="LMARGIN", new_y="NEXT")
    
    return bytes(pdf.output())

def test_lab_extraction_flags_abnormal_values(sample_cbc_pdf_bytes):
    result = analyze_lab_report(sample_cbc_pdf_bytes, "cbc_panel.pdf")
    assert "tests" in result
    assert len(result["tests"]) >= 4
    
    # Check WBC
    wbc = next((t for t in result["tests"] if "WBC" in t["test_name"].upper()), None)
    assert wbc is not None
    assert wbc["value"] == 15.4
    assert wbc["status"] == "HIGH"
    
    # Check CRP
    crp = next((t for t in result["tests"] if "CRP" in t["test_name"].upper()), None)
    assert crp is not None
    assert crp["value"] == 48.2
    assert crp["status"] == "HIGH"

    # Check Hemoglobin
    hb = next((t for t in result["tests"] if "HEMOGLOBIN" in t["test_name"].upper()), None)
    assert hb is not None
    assert hb["status"] == "NORMAL"

    assert result["abnormal_count"] >= 2
    assert len(result["critical_alerts"]) >= 1

def test_lab_extraction_missing_reference_range():
    # Review Focus #2: when reference range missing, parser flags reference_range_missing without crashing
    text = "Serum Troponin I: 0.04 ng/mL"
    result = analyze_lab_report(text.encode("utf-8"), "troponin.txt")
    assert len(result["tests"]) > 0
    test = result["tests"][0]
    assert test["value"] == 0.04
    assert "Troponin" in test["test_name"]
    # Check that it didn't fail
    assert result["quality_adequate"] is True

