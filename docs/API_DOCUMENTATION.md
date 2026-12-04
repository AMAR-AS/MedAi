# MedReport AI — REST API Documentation

The MedReport AI backend is built on **FastAPI** and provides a fully asynchronous, modular OpenAPI 3.1 specification for multimodal medical analysis, clinical report generation, and doctor-in-the-loop review.

- **Base URL:** `http://localhost:8000/api`
- **Interactive Documentation:** `http://localhost:8000/docs` (Swagger UI) / `http://localhost:8000/redoc` (ReDoc)

---

## 1. Authentication & Security

All protected clinical endpoints require standard Bearer token authentication:
```http
Authorization: Bearer <jwt_access_token>
```
To obtain an authentication token, submit credentials to the login route:
`POST /api/auth/login`

---

## 2. Patient & Examination Management

### Create Patient
- **Endpoint:** `POST /api/patients/`
- **Request Body:**
```json
{
  "mrn": "MRN-2026-001",
  "full_name": "Authentic Research Subject",
  "date_of_birth": "1968-05-14",
  "gender": "F",
  "contact_phone": "+1-555-0199",
  "medical_history": "Hypertension, chronic cough"
}
```
- **Response (201 Created):**
```json
{
  "id": "c1f7b82e-9d2a-4318-912b-3e5b4f6920aa",
  "mrn": "MRN-2026-001",
  "full_name": "Authentic Research Subject",
  "created_at": "2026-11-07T12:00:00Z"
}
```

### Create Examination
- **Endpoint:** `POST /api/examinations/`
- **Request Body:**
```json
{
  "patient_id": "c1f7b82e-9d2a-4318-912b-3e5b4f6920aa",
  "indication": "Suspected pneumonia and respiratory distress",
  "encounter_type": "INPATIENT"
}
```

---

## 3. Individual Modality Analysis Endpoints

### 3.1 Chest Radiography Analysis
- **Endpoint:** `POST /api/xray/analyze`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `file` (Binary image: PNG, JPG, DICOM)
- **Response (200 OK):**
```json
{
  "top_finding": {
    "label": "Consolidation",
    "probability": 0.842,
    "severity": "Severe"
  },
  "findings": [
    {"label": "Consolidation", "probability": 0.842, "severity": "Severe"},
    {"label": "Effusion", "probability": 0.718, "severity": "Moderate"},
    {"label": "Infiltration", "probability": 0.655, "severity": "Moderate"}
  ],
  "heatmap_base64": "data:image/png;base64,iVBORw0KGgo...",
  "original_base64": "data:image/png;base64,iVBORw0KGgo...",
  "quality_adequate": true,
  "uncertainty_flag": false,
  "model_name": "DenseNet-121-XRV",
  "metrics": {
    "gradcam_target_class": "Consolidation",
    "estimated_opacity_coverage_pct": 24.6
  }
}
```

### 3.2 Brain MRI Tumor Segmentation
- **Endpoint:** `POST /api/mri/analyze`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `file` (Binary image or NIfTI: PNG, JPG, `.nii.gz`)
- **Response (200 OK):**
```json
{
  "tumor_detected": true,
  "tumor_type": "Glioma",
  "tumor_confidence": 0.885,
  "tumor_area_cm2": 4.68,
  "estimated_volume_cm3": 8.66,
  "quality_adequate": true,
  "uncertainty_flag": false,
  "mask_base64": "data:image/png;base64,...",
  "original_base64": "data:image/png;base64,...",
  "model_name": "MONAI-BraTS-UNet",
  "metrics": {
    "slice_dimensions": "256x256",
    "slice_plane": "Axial",
    "intracranial_brain_pixels": 28410,
    "lesion_pixels": 600,
    "is_nifti": false
  }
}
```

### 3.3 12-Lead ECG Cardiology Analysis
- **Endpoint:** `POST /api/ecg/analyze`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `file` (CSV time-series or 12-lead array), optional `sampling_rate` (default 250)
- **Response (200 OK):**
```json
{
  "heart_rate_bpm": 64,
  "rhythm_classification": "Normal Sinus Rhythm",
  "confidence": 0.90,
  "all_rhythm_probabilities": {
    "Normal Sinus Rhythm": 0.90,
    "Atrial Fibrillation": 0.05,
    "Sinus Tachycardia": 0.02,
    "Sinus Bradycardia": 0.01,
    "Myocardial Infarction / Ischemia": 0.01,
    "Conduction Disturbance": 0.01,
    "Ventricular Arrhythmia": 0.00
  },
  "intervals_ms": {
    "pr_interval": 165,
    "qrs_duration": 84,
    "qt_interval": 390,
    "qtc_interval": 400
  },
  "waveform_points": [
    {"time_ms": 0.0, "voltage_mv": -0.055, "is_r_peak": false},
    {"time_ms": 10.0, "voltage_mv": -0.051, "is_r_peak": false}
  ],
  "quality_adequate": true,
  "model_name": "ResNet1D-PTBXL"
}
```

### 3.4 Clinical Laboratory Analysis (Dual-Path)
- **Endpoint:** `POST /api/lab/analyze`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `file` (PDF report or CSV structured observations)
- **Response (200 OK):**
```json
{
  "tests": [
    {
      "test_name": "White Blood Cells (WBC)",
      "value": 15.4,
      "unit": "10^3/uL",
      "reference_range": "4.5 - 11.0",
      "status": "HIGH"
    },
    {
      "test_name": "Platelet Count",
      "value": 440.0,
      "unit": "10^3/uL",
      "reference_range": "150.0 - 450.0",
      "status": "NORMAL"
    }
  ],
  "abnormal_count": 1,
  "total_tests": 2,
  "critical_alerts": [],
  "quality_adequate": true,
  "extraction_method": "ocr",
  "dataset_source": "PhysioNet MIMIC-IV v2.2 Clinical Database"
}
```

---

## 4. Multimodal Synthesis & Report Generation

### Synthesize Multimodal Findings
- **Endpoint:** `POST /api/multimodal/synthesize`
- **Request Body:** Aggregated results payload from modalities.
- **Response (200 OK):**
```json
{
  "unified_findings": [...],
  "correlations": [
    {
      "modalities": ["xray", "lab"],
      "category": "Infectious / Inflammatory Correlation",
      "confidence": "High",
      "observation": "Consolidation on chest radiograph correlates with elevated WBC (15.4)."
    }
  ],
  "discordances": [],
  "missing_examinations": [],
  "risk_level": "High",
  "encounter_linkage_status": "VERIFIED_SAME_PATIENT"
}
```

### Generate Generative Clinical Report (Qwen3-4B + LoRA)
- **Endpoint:** `POST /api/llm/generate-report`
- **Request Body:** Aggregated diagnostic findings payload.
- **Response (200 OK):**
```json
{
  "report_id": "rep-7f2a-89",
  "status": "DRAFT",
  "findings_text": "Chest radiograph demonstrates marked consolidation...",
  "impression_text": "Acute right lower lobe community-acquired pneumonia...",
  "recommendations_text": "Initiate empiric antibiotic coverage per ATS/IDSA guidelines...",
  "limitations": "PRELIMINARY AI REPORT — Requires qualified physician sign-off.",
  "execution_mode": "DETERMINISTIC_FALLBACK",
  "qa_validation": {
    "is_valid": true,
    "confidence_score": 0.98,
    "hallucination_flags": [],
    "model_information": {
      "adapter_name": "medreport-qwen3-4b",
      "adapter_verified_on_disk": true,
      "epochs": 3,
      "lora_r": 8,
      "lora_alpha": 16
    }
  }
}
```

### Doctor-in-the-Loop Sign-Off & Electronic Signature
- **Endpoint:** `POST /api/reports/{report_id}/approve`
- **Request Body:**
```json
{
  "clinician_id": "DOC-9921",
  "clinician_name": "Dr. Sarah Jenkins, MD",
  "clinician_license": "MA-MD-881920",
  "amendments_text": "Reviewed and verified against authentic imaging findings.",
  "signature_hash": "sha256-verified-signature-digest"
}
```
- **Response (200 OK):** Returns the sealed clinical report with `FINAL_APPROVED` status and timestamped digital signature block.

