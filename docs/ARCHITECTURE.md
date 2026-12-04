# MedReport AI — Existing Architecture Specification

**System:** MedReport AI (Multimodal Medical Analysis and Intelligent Clinical Report Generation Platform)  
**Document Version:** 1.0.0 (Post-Audit Specification)  
**Date:** November 7, 2026  

---

## 1. System Overview & Architectural Topology

MedReport AI is designed as a decoupled, hybrid-ready clinical decision-support platform. It bridges high-throughput medical perception models (computer vision, digital signal processing, OCR/NLP) with generative AI report synthesis, protected by an automated Clinical Quality Assurance Agent and a strict Doctor-in-the-Loop review and electronic sign-off workflow.

```mermaid
flowchart TD
    subgraph ClientLayer["Frontend Clinical Workstation (React 19 + Vite + Tailwind CSS)"]
        UI_Dash["Dashboard & Patient Roster"]
        UI_Modal["New Examination & Ingestion Modal"]
        UI_View["Interactive Modality Viewer\n(Grad-CAM Slider / MRI Mask / ECG Canvas)"]
        UI_Syn["Multimodal Correlation Card\n(Concordance & Discordance)"]
        UI_Rep["Clinical Report Editor & Sign-Off\n(Voice Dictation + PDF Export)"]
    end

    subgraph APILayer["FastAPI REST Backend (Port 8000)"]
        API_Auth["/api/auth\n(JWT Clinician Auth & RBAC)"]
        API_Pat["/api/patients\n(Demographics & History)"]
        API_Exam["/api/examinations\n(Upload, Inference & Aggregation)"]
        API_Rep["/api/reports\n(Drafting, Review & PDF Export)"]
        API_LLM["/api/llm\n(Model Info & Direct Synthesis)"]
    end

    subgraph ServiceLayer["Core Business Logic & Orchestration"]
        S_Exam["Examination Service"]
        S_Multi["Multimodal Synthesis Engine"]
        S_RAG["RAG Clinical Guidelines Engine"]
        S_LLM["LLM Service & Model Manager"]
        S_QA["Clinical QA Validation Agent"]
        S_PDF["Vector PDF Generator (fpdf2)"]
        S_DeID["HIPAA Safe Harbor De-Identifier"]
    end

    subgraph PerceptionLayer["Deep Learning Diagnostic Perception Engines"]
        E_CXR["Radiology Engine\nDenseNet-121 (TorchXRayVision)\n+ Grad-CAM Attribution"]
        E_MRI["Neuro-Oncology Engine\nMONAI U-Net (BraTS)\n+ Volumetric Quantitation"]
        E_ECG["Cardiology Engine\n1D ResNet (PTB-XL)\n+ Pan-Tompkins QRS Detection"]
        E_Lab["Laboratory Engine\nEasyOCR CRNN + PyPDF\n+ Reference Range Engine"]
    end

    subgraph StorageLayer["Persistence & Artifact Storage"]
        DB[(SQLite: medreport.db\nSQLAlchemy 2.0 ORM)]
        FS_Uploads["storage/uploads/\n(Original Artifacts)"]
        FS_Reports["storage/generated_reports/\n(Sealed Clinical PDFs)"]
        FS_Audit["storage/audit_log.jsonl\n(HIPAA Immutable Log)"]
        FS_Checkpoints["ai/llm/artifacts/checkpoints/\n(Qwen3-4B LoRA Adapter)"]
    end

    UI_Dash <--> API_Pat
    UI_Modal --> API_Exam
    UI_View <--> API_Exam
    UI_Syn <--> API_Exam
    UI_Rep <--> API_Rep

    API_Exam --> S_Exam
    API_Rep --> S_Exam
    API_LLM --> S_LLM

    S_Exam --> E_CXR
    S_Exam --> E_MRI
    S_Exam --> E_ECG
    S_Exam --> E_Lab

    E_CXR --> S_Multi
    E_MRI --> S_Multi
    E_ECG --> S_Multi
    E_Lab --> S_Multi

    S_Multi --> S_RAG
    S_RAG --> S_LLM
    S_LLM --> S_QA
    S_QA --> S_PDF

    S_Exam <--> DB
    S_PDF --> FS_Reports
    API_Rep --> FS_Audit
    S_Exam --> FS_Uploads
    S_LLM <--> FS_Checkpoints
```

---

## 2. Frontend Layer Architecture

The frontend is implemented in `frontend/` as a Single Page Application (SPA) utilizing:
- **Framework:** React 19.3.1 with Vite 8.3.6 (ES Modules)
- **Styling:** Tailwind CSS 4.3.5 with `@tailwindcss/vite`
- **Component File Format:** JSX (`.jsx`) components with custom UI component primitives in `frontend/src/components/ui/`
- **Iconography:** `lucide-react` (Stethoscope, Activity, Layers, Brain, Heart, FileSpreadsheet, ShieldCheck, etc.)
- **HTTP Client:** `axios` configured with proxy routing to `http://127.0.0.1:8000`

### 2.1 Component Breakdown

```
frontend/src/
├── App.jsx                        # Master Application Shell & Tab Router (Dashboard vs. Workstation)
├── main.jsx                       # React DOM Entrypoint
├── index.css                      # Tailwind Utility Setup & Global Clinical Dark Palette
├── assets/                        # Static Branding & Hero Assets
├── components/
│   ├── Navbar.jsx                 # Global Hospital Header, Clinician Profile Badge, System Health
│   ├── DashboardOverview.jsx      # High-Level Metrics (Patients, Exams, Modalities, Quick Actions)
│   ├── NewExaminationModal.jsx    # Patient Registration & Modality Checklist Dialog
│   ├── ModalityViewer.jsx         # Interactive Diagnostic Viewer:
│   │                              #   - CXR: Dual view + interactive Grad-CAM opacity slider
│   │                              #   - MRI: Slice viewer + toggleable U-Net lesion segmentation mask
│   │                              #   - ECG: Canvas-rendered 250Hz waveform with R-peak flags & metrics
│   │                              #   - Lab: Tabular test results with HIGH/LOW/CRITICAL status badges
│   │                              #   - Uncertainty & scan quality alert banners
│   ├── MultimodalSummaryCard.jsx  # Cross-modality clinical correlation & discordance inspector
│   ├── ReportEditorAndApproval.jsx# GenAI Report Draft Editor, QA status card, Web Speech voice dictation,
│   │                              # Clinician electronic approval block, sealed PDF download button
│   ├── SampleCaseLoader.jsx       # 1-Click clinical demonstration scenario switcher
│   ├── ErrorBoundary.jsx          # React component exception guard
│   └── ui/                        # Accessible UI Primitives:
│       ├── badge.jsx              # Status, severity, and uncertainty badges
│       ├── button.jsx             # Standardized clinical workstation action buttons
│       ├── card.jsx               # Glassmorphic bordered clinical data containers
│       └── dialog.jsx             # Accessible modal container
```

---

## 3. Backend Layer Architecture

The backend is built in `backend/` using Python 3.12, FastAPI, and SQLAlchemy 2.0.

### 3.1 Core Modules & Services

```
backend/
├── requirements.txt               # Declared Python dependencies
└── app/
    ├── main.py                    # FastAPI application initialization, CORS, and router registration
    ├── core/
    │   ├── config.py              # Application configuration (Pydantic BaseSettings)
    │   ├── security.py            # JWT authentication, password hashing (bcrypt), token validation
    │   └── deidentification.py    # HIPAA § 164.514(b) Safe Harbor PHI scrubber (MRN, SSN, phone, email)
    ├── db/
    │   ├── database.py            # SQLite engine, session factory (`get_db`), declarative base
    │   └── models.py              # SQLAlchemy relational models (Patient, Examination, ModalityResult, ClinicalReport)
    ├── schemas/
    │   ├── patient.py             # Pydantic schemas for Patient creation and response
    │   ├── examination.py         # Schemas for Examination, ModalityResult, and ClinicalReport
    │   └── ai_report.py           # Structured schema for AI-generated clinical report payload
    ├── api/
    │   ├── auth.py                # Login, registration, clinician profile (`/api/auth`)
    │   ├── patients.py            # CRUD operations for patient records (`/api/patients`)
    │   ├── examinations.py        # Examination creation, multi-file upload, inference, case demo (`/api/examinations`)
    │   ├── reports.py             # Report drafting, physician review, electronic sign-off, PDF download (`/api/reports`)
    │   └── llm.py                 # LLM metadata, direct report generation, QA validation (`/api/llm`)
    ├── services/
    │   ├── examination_service.py # Examination lifecycle management and query repository
    │   ├── patient_service.py     # Patient demographic registry
    │   ├── xray_service.py        # Bridge to DenseNet-121 perception engine
    │   ├── mri_service.py         # Bridge to MONAI BraTS U-Net perception engine
    │   ├── ecg_service.py         # Bridge to 1D ResNet cardiology engine & synthetic generator
    │   ├── lab_service.py         # Bridge to EasyOCR & regex laboratory parser
    │   ├── multimodal_service.py  # Cross-modality correlation, concordance, and discordance logic
    │   ├── llm_report_service.py  # Evidence normalization, RAG guidelines integration, report drafting
    │   ├── llm_service.py         # Adapter lifecycle manager and execution router (CUDA vs. local fallback)
    │   ├── report_qa_agent.py     # Deterministic clinical QA agent checking hallucinations against sources
    │   ├── pdf_export_service.py  # Vector PDF generation using `fpdf2` with hospital letterhead and signatures
    │   └── timeline_service.py    # Longitudinal comparison across sequential patient examinations
    ├── models/                    # Legacy / redundant model definitions (ChestXRayCNN, BrainMRINet, ECG1DCNN)
    └── utils/
        └── lab_ranges.py          # Clinical laboratory reference ranges and critical boundaries
```

---

## 4. AI Modality Diagnostic Perception Engines

The core artificial intelligence perception pipelines are decoupled under `ai/`:

```
ai/
├── chest_xray/                    # Modality 1: Radiology
│   ├── configs/config.py          # 18 Pathology classes, severity thresholds, model metadata
│   ├── preprocessing/transforms.py# Image normalization, DICOM/PNG decoding, quality checks
│   ├── inference/gradcam.py       # DenseNetGradCAM hook on denseblock4 + JET colormap blend
│   ├── inference/pipeline.py      # ChestXRayInferenceService (Singleton, TorchXRayVision DenseNet-121)
│   ├── training/                  # Training script templates
│   └── evaluation/evaluator.py    # AUROC, Precision, Recall evaluator
├── brain_mri/                     # Modality 2: Neuro-Oncology
│   ├── configs/config.py          # Tumor types (Glioma, Meningioma, Pituitary), pixel area, depth factors
│   ├── preprocessing/transforms.py# NIfTI & 2D slice normalization, intracranial mask extraction
│   ├── training/model.py          # BraTSUNetModel (MONAI 2D U-Net + classification head)
│   ├── inference/pipeline.py      # BrainMRIInferenceService (Lesion mask, area cm², volume cm³)
│   └── evaluation/evaluator.py    # Dice coefficient and volumetric IoU evaluator
├── ecg/                           # Modality 3: Cardiology
│   ├── configs/config.py          # Arrhythmia categories, sampling rates (250Hz/500Hz), interval norms
│   ├── preprocessing/signal_processing.py # SciPy bandpass filter, Pan-Tompkins QRS, interval calculation
│   ├── training/model.py          # ECG1DResNet (Residual 1D CNN with adaptive pooling)
│   ├── inference/pipeline.py      # ECGInferenceService (Heart rate, rhythm classification, intervals)
│   └── evaluation/evaluator.py    # Macro F1, Confusion Matrix, and rhythm accuracy evaluator
├── laboratory/                    # Modality 4: Clinical Laboratory
│   ├── configs/config.py          # Standard clinical parameters, units, reference intervals
│   ├── ocr/ocr_engine.py          # LaboratoryOCREngine (pypdf digital stream + EasyOCR visual fallback)
│   ├── extraction/parser.py       # Regex line parser (tabular, colon-separated, bracketed ranges)
│   ├── service.py                 # LaboratoryAnalysisService (Line-by-line parsing & critical alerts)
│   └── validation/evaluator.py    # Character accuracy and field extraction accuracy evaluator
├── report_engine/                 # Evidence & RAG Synthesis
│   └── rag_guidelines.py          # ATS/IDSA, ACC/AHA, NCCN, AHA/HRS clinical practice guidelines retrieval
├── llm/                           # Generative AI Language Model Pipeline
│   ├── configs/                   # model_config.yaml, lora_config.yaml, inference_config.yaml
│   ├── artifacts/checkpoints/     # medreport-qwen3-4b/final_adapter/ (adapter_model.safetensors, 66MB)
│   ├── inference/load_model.py    # MedReportLLMManager (Singleton Hugging Face model loader)
│   ├── inference/generate_report.py# Structured JSON prompt execution & extraction
│   ├── training/train_lora.py     # QLoRA fine-tuning script
│   └── scripts/                   # Dataset preparation, tokenization, validation scripts
└── shared/
    ├── manifest_schema.py         # Standardized CSV manifest schema
    └── splitting.py               # Patient-level stratified split utility (leakage prevention)
```

---

## 5. Database Relational Architecture

The SQLite database (`medreport.db`) implements a clean relational schema managed via SQLAlchemy 2.0:

```mermaid
erDiagram
    PATIENT ||--o{ EXAMINATION : "has"
    EXAMINATION ||--o{ MODALITY_RESULT : "contains"
    EXAMINATION ||--o| CLINICAL_REPORT : "generates"

    PATIENT {
        string id PK "UUID"
        string mrn UK "Index"
        string full_name "Text"
        int age "Integer"
        string gender "Text"
        text medical_history "Text"
        datetime created_at "UTC Timestamp"
    }

    EXAMINATION {
        string id PK "UUID"
        string patient_id FK "References PATIENT"
        string status "PENDING | ANALYZING | COMPLETED | ERROR"
        json modality_types "['xray', 'mri', 'ecg', 'lab']"
        text clinical_indication "Text"
        text notes "Text"
        datetime created_at "UTC Timestamp"
    }

    MODALITY_RESULT {
        string id PK "UUID"
        string examination_id FK "References EXAMINATION"
        string modality "xray | mri | ecg | lab"
        json findings_json "Structured AI Predictions"
        json metrics_json "Dimensions, Confidences, Coverage"
        string artifact_path "Path on storage"
        datetime created_at "UTC Timestamp"
    }

    CLINICAL_REPORT {
        string id PK "UUID"
        string examination_id FK "References EXAMINATION (Unique)"
        string status "DRAFT | APPROVED | REVISED | REJECTED"
        text indication "Clinical Question"
        text findings_text "Evidence-Grounded Observations"
        text impression_text "Multimodal Diagnostic Synthesis"
        text recommendations_text "Evidence-Based Next Steps"
        text limitations "Mandatory Clinical Disclaimer"
        json qa_validation_json "Hallucination Check Results"
        text doctor_notes "Clinician Review Amendments"
        string approved_by "Signing Physician Identity"
        datetime approved_at "Sign-Off Timestamp"
        int version "Revision Counter"
        datetime created_at "UTC Timestamp"
    }
```

---

## 6. End-to-End Multimodal Clinical Workflow

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Attending Physician
    participant UI as React Workstation
    participant API as FastAPI Backend
    participant Engine as Diagnostic AI Engines
    participant RAG as Guidelines Engine
    participant LLM as Qwen3-4B / Clinical LLM
    participant QA as AI Clinical QA Agent
    participant DB as SQLite & File Storage

    Clinician->>UI: Register Patient & Select Modalities
    UI->>API: POST /api/examinations/ (Create Exam)
    API->>DB: Save Patient & Examination (Status: PENDING)

    Clinician->>UI: Upload Diagnostic Files (CXR, MRI, ECG, Lab)
    UI->>API: POST /api/examinations/{id}/upload-modality
    API->>DB: Store raw files in storage/uploads/
    API->>Engine: Asynchronous AI Inference (CPU Threadpool)
    Engine-->>API: Structured Findings + Heatmap/Mask/Waveform
    API->>DB: Save ModalityResult
    API-->>UI: Return Modality Predictions & Visualizations

    Clinician->>UI: Click "Generate AI Clinical Report"
    UI->>API: POST /api/examinations/{id}/generate-report
    API->>Engine: Synthesize Cross-Modal Correlations & Discordances
    API->>RAG: Retrieve Clinical Practice Guidelines (ATS, ACC, NCCN)
    API->>LLM: Ingest Validated Findings + Guidelines -> Generate Draft JSON
    LLM-->>API: Structured Draft (Findings, Impression, Next Steps)
    API->>QA: Verify Hallucinations & Metric Grounding
    QA-->>API: QA Validation Passed (0 Hallucinations)
    API->>DB: Save ClinicalReport (Status: DRAFT)
    API-->>UI: Render Preliminary Report Draft in Editor

    Clinician->>UI: Review Draft, Edit Notes, Sign Electronic Approval
    UI->>API: POST /api/reports/{id}/approve (Doctor Identity, Notes)
    API->>DB: Update ClinicalReport (Status: APPROVED, Timestamp)
    API->>DB: Append Immutable Record to storage/audit_log.jsonl
    API->>UI: Confirmation + PDF Download Ready

    Clinician->>UI: Download Sealed Clinical Report
    UI->>API: GET /api/reports/{id}/export-pdf
    API-->>Clinician: Return Official Sealed Vector PDF
```

---

## 7. Security, Privacy & Compliance Controls

1. **HIPAA Safe Harbor De-Identification (`backend/app/core/deidentification.py`):**
   - Automatically detects and redacts 18 HIPAA Safe Harbor Direct Identifiers from clinical notes and indications prior to passing them to language model pipelines.
   - Covers Medical Record Numbers (MRN), Social Security Numbers (SSN), telephone numbers, email addresses, and specific dates.
2. **Role-Based Access Control (`backend/app/core/security.py`):**
   - JWT tokens signed with HMAC-SHA256 protecting administrative and sign-off endpoints.
   - Roles supported: `RADIOLOGIST`, `CARDIOLOGIST`, `ATTENDING_PHYSICIAN`, `CLINICAL_RESEARCHER`.
3. **Immutable Audit Logging (`storage/audit_log.jsonl`):**
   - In compliance with 45 CFR § 164.312(b), all report creations, modifications, and physician sign-offs generate an append-only JSONL audit event with UTC timestamp, user ID, IP address, and examination identifier.
4. **Input Sanitization & Upload Safeguards:**
   - Maximum upload size strictly capped at 50 MB (`MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024`).
   - Strict file extension allowlists enforced per modality; automatic rejection of executable file extensions (`.exe`, `.bat`, `.cmd`, `.sh`, `.py`, `.js`, etc.).

