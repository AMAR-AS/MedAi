# MedReport AI — LLM Application Integration Guide

## 1. End-to-End System Integration Flow

```text
[ Patient Examination ]
          |
          +---> Chest X-Ray Model (DenseNet-121) ----> Structured CXR Findings
          |
          +---> Brain MRI Model (MONAI U-Net) --------> Structured MRI Findings
          |
          +---> ECG Model (1D-ResNet) ---------------> Structured ECG Findings
          |
          +---> Laboratory OCR (EasyOCR / Regex) -----> Structured Lab Analytes
          |
          v
[ Backend Findings Normalizer & Synthesizer ]
          |
          v
[ Fine-Tuned Qwen3-4B MedReport LoRA Adapter ]
          |
          v
[ Structured Preliminary Clinical Report JSON ]
          |
          v
[ Clinical QA Validation Agent ] (Checks Hallucinations, Grounding, Sections)
          |
          v
[ SQLite Database: ClinicalReport Table ] (Status: DRAFT, Version: 1)
          |
          v
[ React Frontend: ReportEditorAndApproval Component ]
          |
          v
[ Licensed Physician Review, Dictation, Revision & Sign-off ]
```

---

## 2. API Endpoints

Once integrated in Stages 9-10, the backend exposes:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/llm/generate-report` | Generates evidence-grounded report draft using fine-tuned adapter. |
| `POST` | `/api/llm/validate-report` | Executes clinical QA validation on report draft. |
| `GET` | `/api/llm/model-info` | Returns active base model ID, revision, adapter version, and hardware backend. |
| `GET` | `/api/llm/health` | Diagnostic health check verifying model memory allocation. |

---

## 3. Local vs Persistent Production Deployment

### Mode A: Local Development (Windows 11 Laptop)
- The local laptop runs FastAPI backend and React frontend.
- When no local GPU adapter is present, the backend uses the existing deterministic synthesis engine as an immediate zero-latency fallback.
- Enables complete UI, PDF export, authentication, and clinical review development without requiring cloud GPU connections.

### Mode B: Cloud / Hosted GPU Inference
- For high-throughput production inference, the fine-tuned adapter is hosted on a persistent GPU container (e.g. RunPod, Vast.ai, GCP Vertex AI, or Hugging Face Dedicated Endpoint).
- Configured via environment variables in `.env`:
  ```env
  LLM_INFERENCE_MODE="remote"
  LLM_REMOTE_ENDPOINT="https://your-gpu-service.internal/v1/generate"
  ```
- Or loaded locally on an on-premise workstation with an NVIDIA GPU using `load_in_4bit=True`.

---

## 4. Medical Safety & Audit Trail

1. **Mandatory Preliminary Disclaimer:** Every generated report has `status: "DRAFT"` and displays:
   > *"AI-generated preliminary draft — requires qualified clinician review."*
2. **Audit Logging:** Every report generation, clinician edit, version bump, and electronic sign-off is recorded with ISO timestamps, user IDs, and SHA-256 hashes in `storage/audit_log.jsonl`.
3. **No Autonomous Diagnoses:** The LLM is restricted from prescribing treatments or asserting final medical diagnoses independently.

