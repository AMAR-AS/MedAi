# MedReport AI — Dataset Preparation & Clinical Schema Guide

## 1. Synthetic Data Policy & Medical Ethics

The initial datasets provided in `ai/llm/datasets/` are **purely synthetic demonstration examples** engineered to validate:
- End-to-end tokenizer formatting and ChatML generation.
- Schema conformity and Pydantic parsing.
- Colab GPU training mechanics and VRAM bounds.
- Evaluation metrics and hallucination detectors.

> [!CAUTION]
> **Zero Real Patient Data:** No real patient clinical records, protected health information (PHI), or HIPAA-covered identifiers exist in this repository. All Medical Record Numbers (`MRN-2026-xxx`) and patient profiles are entirely synthetic.
>
> Never fine-tune an AI model on identifiable patient data or commit clinical records to public version control.

---

## 2. Dataset Records Structure (JSONL)

Every record is stored as a single-line JSON object with three root attributes:
```json
{
  "instruction": "Generate a preliminary structured clinical report from the supplied validated AI findings.",
  "input": {
    "modality": "chest_xray | brain_mri | ecg | laboratory | multimodal",
    "...": "modality-specific clinical observations"
  },
  "output": {
    "modality": "...",
    "summary": "...",
    "primary_finding": "...",
    "confidence_level": "...",
    "uncertainties": ["..."],
    "limitations": ["..."],
    "review_status": "requires_clinician_review | rejected_unsupported_input | rejected_invalid_payload"
  }
}
```

---

## 3. Modality-Specific Schemas

### A. Chest Radiography (CXR)
- **Input:**
  - `findings`: Array of `{label: str, probability: float, severity: str}`.
  - `metrics`: `{estimated_opacity_coverage_pct: float, gradcam_target_class: str}`.
  - `quality_adequate`: `bool`.
  - `uncertainty_flag`: `bool`.
- **Output:**
  - `summary`: Radiographic lung field and cardiac silhouette description.
  - `primary_finding`: Diagnostic condition (e.g., Pneumonia, Cardiomegaly, Normal).
  - `uncertainties`: Technical limits (e.g., AP magnification, subpulmonic effusion).

### B. Brain MRI (Neuro-Oncology)
- **Input:**
  - `tumor_detected`: `bool`.
  - `tumor_type`: `str` (Glioma, Meningioma, Pituitary Adenoma).
  - `tumor_confidence`: `float`.
  - `tumor_area_cm2`: `float`.
  - `estimated_volume_cm3`: `float`.
  - `slice_plane`: `str` (Axial, Coronal, Sagittal).
- **Output:**
  - `measurements`: Quantitative 2D area and 3D volumetric segmentation.
  - `uncertainties`: Histopathologic biopsy requirements and vasogenic edema disclaimers.

### C. 12-Lead Electrocardiogram (ECG)
- **Input:**
  - `rhythm_classification`: `str` (Normal Sinus Rhythm, Atrial Fibrillation, Sinus Bradycardia).
  - `heart_rate_bpm`: `int`.
  - `intervals_ms`: `{pr_interval: int, qrs_duration: int, qtc_interval: int}`.
- **Output:**
  - `summary`: Electrophysiological rhythm and rate analysis.
  - `measurements`: Conduction intervals and hemodynamic risk notes.

### D. Clinical Laboratory Analysis
- **Input:**
  - `tests`: Array of `{test_name: str, value: float, unit: str, reference_range: str, status: str}`.
  - `abnormal_count`: `int`.
  - `critical_alerts`: Array of urgent alert strings.
- **Output:**
  - `summary`: Consolidated hematologic/biochemical profile.
  - `critical_alerts`: Urgent physician notification requirements.

### E. Multimodal Coherent Synthesis
- **Input:**
  - `modalities_present`: Array of uploaded modalities.
  - `patient_reference`: Verified patient MRN.
  - `findings`: Dictionary mapping each modality to its validated observations.
- **Output:**
  - `concordance`: Degree of agreement between diagnostic modalities.
  - `modality_breakdown`: Itemized observations per modality.

---

## 4. Execution Commands

### Validate Dataset Splits
```powershell
python ai/llm/scripts/validate_dataset.py
```
Checks schema completeness, probability ranges $[0.0, 1.0]$, deduplication, and cross-split leakage.

### Build ChatML Formatted Splits
```powershell
python ai/llm/scripts/prepare_dataset.py
```
Outputs `train_chatml.jsonl`, `validation_chatml.jsonl`, and `test_chatml.jsonl` in `ai/llm/datasets/processed/`.

