# Dataset Card: MedReport AI Instruction Tuning Dataset

## Dataset Summary
The MedReport AI dataset is a structured, instruction-tuning dataset designed to train Large Language Models (specifically `Qwen/Qwen3-4B` and compatible instruct variants) to synthesize evidence-grounded preliminary clinical reports from upstream validated multimodal deep learning findings.

**Important Note:** The initial records provided in this repository are **explicitly synthetic pipeline-testing examples** constructed to validate schema integrity, chat template application, QLoRA fine-tuning mechanics, Colab GPU memory bounds, and FastAPI serving. They do NOT represent real patient clinical records and are not sufficient for direct clinical deployment without qualified professional expansion.

## Supported Modalities & Task Scenarios
1. **Chest Radiography (CXR)**:
   - Inputs: DenseNet-121 multi-label pathology probabilities, primary finding, Grad-CAM coverage metrics, scan quality flags.
   - Outputs: Structured preliminary radiology observations, primary finding, confidence level, technical uncertainties, mandatory clinician review flag.
2. **Brain MRI (Neuro-Oncology)**:
   - Inputs: MONAI U-Net segmentation mask metrics, tumor subtyping (Glioma, Meningioma, Pituitary), cross-sectional area (cm²), 3D volume (cm³), slice plane.
   - Outputs: Volumetric neuro-oncology observations, mass effect warnings, tissue biopsy recommendations.
3. **12-Lead Electrocardiogram (ECG)**:
   - Inputs: 1D-ResNet rhythm classifications, heart rate (BPM), conduction intervals (PR, QRS, QTc), electrophysiologic confidence.
   - Outputs: Conduction and rhythm synthesis, rate control evaluation, hemodynamic warnings.
4. **Clinical Laboratory Analysis**:
   - Inputs: OCR-extracted laboratory analytes, test names, quantitative values, measurement units, institutional reference intervals, abnormality flags (`HIGH`, `LOW`, `CRITICAL_HIGH`, `CRITICAL_LOW`).
   - Outputs: Consolidated biochemical/hematologic synthesis, abnormal analyte tables, critical alert disclaimers.
5. **Multimodal Coherent Synthesis**:
   - Inputs: Cross-modality findings for a verified patient MRN, correlation matrices, discordance notices.
   - Outputs: Consolidated impression across multiple diagnostic modalities, clinical concordance assessment, missing examination suggestions.
6. **Safety & Negative Controls**:
   - Empty input payloads.
   - Out-of-bounds confidence values (e.g., probability > 1.0).
   - Degraded scan/signal quality with uncertainty flags.
   - Unsupported modality requests (e.g., ultrasound, CT).

## Dataset Schema
Every JSONL record conforms to the following strict schema:
```json
{
  "instruction": "Generate a preliminary structured clinical report from the supplied validated AI findings.",
  "input": {
    "modality": "chest_xray | brain_mri | ecg | laboratory | multimodal",
    "...": "modality-specific validated findings and measurements"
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

## Licensing & Privacy
- **Source**: Algorithmic synthetic generation and clinical guideline alignment based on approved standard benchmarks (NIH ChestX-ray14, BraTS, PTB-XL, Synthea).
- **PHI / PII**: No Protected Health Information or real patient identifiers exist in this dataset. All MRNs (`MRN-2026-xxx`) and patient names are entirely fictitious.
- **License**: Apache 2.0.

