# MedReport AI — Full API Flow Guide (curl + Swagger)

Base URL: `http://127.0.0.1:8000`  
Swagger UI: `http://127.0.0.1:8000/docs`

---

## Option A — Fastest path (demo cases)

### 1. Load a full demo case (creates patient + exam + runs models + draft report)

```bash
# Case 01 — CXR (pneumonia-style)
curl -s -X POST "http://127.0.0.1:8000/api/examinations/demo/load-case/case_01" | python -m json.tool

# Case 02 — MRI + Lab (brain tumor demo)
curl -s -X POST "http://127.0.0.1:8000/api/examinations/demo/load-case/case_02" | python -m json.tool

# Case 04 — Full multimodal (CXR + MRI + Lab)
curl -s -X POST "http://127.0.0.1:8000/api/examinations/demo/load-case/case_04" | python -m json.tool
```

Save the returned `id` (examination id) and nested `report.id`.

### 2. Approve the report

```bash
REPORT_ID="<paste-report-id>"
curl -s -X POST "http://127.0.0.1:8000/api/reports/${REPORT_ID}/approve" \
  -H "Content-Type: application/json" \
  -d '{"approved_by": "Dr. Demo", "doctor_notes": "Reviewed for research demo"}' | python -m json.tool
```

### 3. Export PDF

```bash
curl -s -o MedReport_demo.pdf \
  "http://127.0.0.1:8000/api/reports/${REPORT_ID}/export-pdf"
echo "Saved MedReport_demo.pdf"
```

---

## Option B — Manual full flow (create → upload → report → PDF)

### Step 1 — Create patient

```bash
curl -s -X POST "http://127.0.0.1:8000/api/patients/" \
  -H "Content-Type: application/json" \
  -d '{
    "mrn": "DEMO-001",
    "full_name": "Demo Patient",
    "age": 55,
    "gender": "M",
    "medical_history": "Research demo case"
  }' | python -m json.tool
```

Copy the returned patient `id`.

### Step 2 — Create examination

```bash
PATIENT_ID="<paste-patient-id>"
curl -s -X POST "http://127.0.0.1:8000/api/examinations/" \
  -H "Content-Type: application/json" \
  -d "{
    \"patient_id\": \"${PATIENT_ID}\",
    \"modality_types\": [\"xray\", \"mri\", \"lab\"],
    \"clinical_indication\": \"Multimodal research evaluation\",
    \"notes\": \"Manual API test\"
  }" | python -m json.tool
```

Copy the returned examination `id`.

### Step 3 — Upload modalities

**Chest X-Ray** (use NIH sample or demo PNG):

```bash
EXAM_ID="<paste-exam-id>"
curl -s -X POST "http://127.0.0.1:8000/api/examinations/${EXAM_ID}/upload-modality" \
  -F "modality=xray" \
  -F "file=@manual_testing_pack/data/01_cxr_cardiomegaly_nih_00000001.png" | python -m json.tool
```

**Brain MRI**:

```bash
curl -s -X POST "http://127.0.0.1:8000/api/examinations/${EXAM_ID}/upload-modality" \
  -F "modality=mri" \
  -F "file=@demo_data/cases/case_02_brain_tumor/brain_mri.png" | python -m json.tool
```

**Laboratory** (CSV or PDF):

```bash
curl -s -X POST "http://127.0.0.1:8000/api/examinations/${EXAM_ID}/upload-modality" \
  -F "modality=lab" \
  -F "file=@manual_testing_pack/data/11_lab_mimic_subject_10000032.csv" | python -m json.tool
```

### Step 4 — Generate report

```bash
curl -s -X POST "http://127.0.0.1:8000/api/examinations/${EXAM_ID}/generate-report" | python -m json.tool
```

Copy `report.id` from the response (or from GET examination).

### Step 5 — Approve report

```bash
REPORT_ID="<paste-report-id>"
curl -s -X POST "http://127.0.0.1:8000/api/reports/${REPORT_ID}/approve" \
  -H "Content-Type: application/json" \
  -d '{"approved_by": "Dr. Demo", "doctor_notes": "Approved for research documentation"}' | python -m json.tool
```

### Step 6 — Export PDF

```bash
curl -s -o MedReport_${REPORT_ID}.pdf \
  "http://127.0.0.1:8000/api/reports/${REPORT_ID}/export-pdf"
```

---

## Swagger UI steps (no curl)

1. Open http://127.0.0.1:8000/docs  
2. **POST /api/examinations/demo/load-case/{case_id}** → try `case_04` → Execute  
3. Copy `report.id` from response  
4. **POST /api/reports/{report_id}/approve** → body: `{"approved_by":"Dr. Demo"}`  
5. **GET /api/reports/{report_id}/export-pdf** → Download file  

For manual upload: use **POST /api/examinations/{exam_id}/upload-modality** with form fields `modality` + `file`.

---

## Useful checks

```bash
# Health
curl -s http://127.0.0.1:8000/api/health | python -m json.tool

# Model info
curl -s http://127.0.0.1:8000/api/examinations/models/info | python -m json.tool

# LLM status
curl -s http://127.0.0.1:8000/api/llm/model-info | python -m json.tool

# List patients / exams
curl -s http://127.0.0.1:8000/api/patients/ | python -m json.tool
curl -s http://127.0.0.1:8000/api/examinations/ | python -m json.tool
```

---

## Demo case map

| Case ID   | Modalities     | Notes                          |
|-----------|----------------|--------------------------------|
| case_01   | xray           | CXR pneumonia-style demo       |
| case_02   | mri + lab      | Brain MRI + lab                |
| case_03   | ecg            | PTB-XL style ECG               |
| case_04   | xray + mri + lab | Full multimodal              |

---

## MRI note (honest)

MRI uses **hybrid_research** mode: classical computer-vision segmentation + optional MONAI U-Net.  
It is **not** a BraTS-trained clinical model. Outputs include `inference_mode`, `segmentation_method`, and a disclaimer. Always review with a physician for any real use.
