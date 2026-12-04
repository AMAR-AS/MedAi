import os
import io
import math
import numpy as np
from PIL import Image, ImageDraw
from fpdf import FPDF

def create_demo_assets():
    base_dir = "demo_data/cases"
    os.makedirs(f"{base_dir}/case_01_pneumonia", exist_ok=True)
    os.makedirs(f"{base_dir}/case_02_brain_tumor", exist_ok=True)
    os.makedirs(f"{base_dir}/case_03_cardiac_arrhythmia", exist_ok=True)
    os.makedirs(f"{base_dir}/case_04_full_multimodal", exist_ok=True)

    # 1. Pneumonia CXR
    img1 = Image.new("RGB", (224, 224), color=(30, 30, 35))
    draw1 = ImageDraw.Draw(img1)
    draw1.ellipse([30, 40, 95, 180], fill=(60, 60, 68))
    draw1.ellipse([125, 40, 190, 180], fill=(70, 70, 78))
    draw1.ellipse([140, 120, 180, 160], fill=(185, 185, 195)) # opacity
    draw1.ellipse([80, 100, 145, 180], fill=(130, 130, 135))
    img1.save(f"{base_dir}/case_01_pneumonia/chest_xray.png")

    # Pneumonia Lab PDF
    pdf1 = FPDF()
    pdf1.add_page()
    pdf1.set_font("Helvetica", "B", 14)
    pdf1.cell(0, 10, "ST. JUDE MEMORIAL LABORATORY", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf1.set_font("Helvetica", "", 10)
    pdf1.cell(0, 7, "Patient: Eleanor Vance | MRN: MRN-2026-001 | Date: 2026-11-06", new_x="LMARGIN", new_y="NEXT")
    pdf1.ln(4)
    pdf1.set_font("Helvetica", "B", 9)
    pdf1.cell(60, 7, "Test Parameter")
    pdf1.cell(35, 7, "Result")
    pdf1.cell(35, 7, "Reference Range")
    pdf1.cell(30, 7, "Units", new_x="LMARGIN", new_y="NEXT")
    pdf1.set_font("Helvetica", "", 9)
    pdf1.cell(60, 6, "White Blood Cells (WBC)")
    pdf1.cell(35, 6, "15.4")
    pdf1.cell(35, 6, "4.5 - 11.0")
    pdf1.cell(30, 6, "10^3/uL", new_x="LMARGIN", new_y="NEXT")
    pdf1.cell(60, 6, "C-Reactive Protein (CRP)")
    pdf1.cell(35, 6, "48.2")
    pdf1.cell(35, 6, "0.0 - 5.0")
    pdf1.cell(30, 6, "mg/L", new_x="LMARGIN", new_y="NEXT")
    pdf1.cell(60, 6, "Hemoglobin (Hb)")
    pdf1.cell(35, 6, "13.8")
    pdf1.cell(35, 6, "12.0 - 16.0")
    pdf1.cell(30, 6, "g/dL", new_x="LMARGIN", new_y="NEXT")
    pdf1.output(f"{base_dir}/case_01_pneumonia/lab_report.pdf")

    # 2. Brain MRI Tumor
    img2 = Image.new("RGB", (256, 256), color=(10, 10, 15))
    draw2 = ImageDraw.Draw(img2)
    draw2.ellipse([28, 20, 228, 236], outline=(180, 180, 190), width=4)
    draw2.ellipse([34, 26, 222, 230], fill=(85, 85, 95))
    draw2.polygon([(118, 90), (128, 140), (124, 160), (120, 110)], fill=(20, 20, 25))
    draw2.polygon([(138, 90), (128, 140), (132, 160), (136, 110)], fill=(20, 20, 25))
    draw2.ellipse([145, 65, 195, 115], fill=(225, 230, 240)) # Tumor
    draw2.ellipse([160, 80, 180, 100], fill=(130, 130, 145)) # Necrosis
    img2.save(f"{base_dir}/case_02_brain_tumor/brain_mri.png")

    pdf2 = FPDF()
    pdf2.add_page()
    pdf2.set_font("Helvetica", "B", 14)
    pdf2.cell(0, 10, "NEURO-ONCOLOGY PRE-OP LABS", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf2.set_font("Helvetica", "", 9)
    pdf2.cell(60, 6, "White Blood Cells (WBC)")
    pdf2.cell(35, 6, "7.8")
    pdf2.cell(35, 6, "4.5 - 11.0")
    pdf2.cell(30, 6, "10^3/uL", new_x="LMARGIN", new_y="NEXT")
    pdf2.cell(60, 6, "Serum Creatinine")
    pdf2.cell(35, 6, "0.9")
    pdf2.cell(35, 6, "0.6 - 1.2")
    pdf2.cell(30, 6, "mg/dL", new_x="LMARGIN", new_y="NEXT")
    pdf2.output(f"{base_dir}/case_02_brain_tumor/lab_report.pdf")

    # 3. Cardiac Arrhythmia ECG CSV & Cardiomegaly CXR
    lines3 = ["time_ms,voltage_mv"]
    # 5 seconds at 250 Hz (1250 samples) of AFib
    np.random.seed(42)
    for i in range(1250):
        t_ms = round(i * 4.0, 1)
        phase = (i % 60) / 60.0
        v = math.sin((phase - 0.45) * math.pi * 10) * 1.35 if (0.42 < phase < 0.58) else 0.0
        v += np.random.normal(0, 0.04)
        lines3.append(f"{t_ms},{round(v, 4)}")
    with open(f"{base_dir}/case_03_cardiac_arrhythmia/ecg_lead_ii.csv", "w") as f:
        f.write("\n".join(lines3))

    img3 = Image.new("RGB", (224, 224), color=(30, 30, 35))
    draw3 = ImageDraw.Draw(img3)
    draw3.ellipse([30, 40, 95, 180], fill=(60, 60, 68))
    draw3.ellipse([125, 40, 190, 180], fill=(70, 70, 78))
    # Cardiomegaly (large heart silhouette CTR > 0.55)
    draw3.ellipse([70, 90, 160, 185], fill=(160, 160, 165))
    img3.save(f"{base_dir}/case_03_cardiac_arrhythmia/chest_xray.png")

    # 4. Full Multimodal copy
    img1.save(f"{base_dir}/case_04_full_multimodal/chest_xray.png")
    img2.save(f"{base_dir}/case_04_full_multimodal/brain_mri.png")
    with open(f"{base_dir}/case_04_full_multimodal/ecg_lead_ii.csv", "w") as f:
        f.write("\n".join(lines3))
    pdf1.output(f"{base_dir}/case_04_full_multimodal/lab_report.pdf")

if __name__ == "__main__":
    create_demo_assets()
    print("Demo assets created successfully.")

