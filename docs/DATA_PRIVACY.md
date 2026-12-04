# Clinical Data Privacy, De-Identification & Regulatory Compliance
**Platform:** MedReport AI Research Platform  
**Standard:** HIPAA Safe Harbor, Research Ethics Governance, and Human-in-the-Loop Oversight

---

## 1. Compliance Statement & Ethics Standard

MedReport AI is engineered in strict compliance with the **Health Insurance Portability and Accountability Act (HIPAA)** Safe Harbor de-identification regulations (45 CFR § 164.514(b)(2)) and the ethical requirements governing biomedical research data.

All datasets integrated into MedReport AI (PTB-XL, MIMIC-IV Demo, NIH ChestX-ray14, BraTS 2024) have undergone institutional de-identification protocols by their respective academic originators.

---

## 2. De-Identification Architecture

### A. Protected Health Information (PHI) Removal

1. **Direct Identifiers Stripped:**
   - Patient names, social security numbers, medical record numbers (MRNs), hospital admission numbers, telephone numbers, and residential addresses are removed.
   - Genuine clinical files use randomly allocated study numbers (e.g. `06000_lr`, `00000001_000.png`, `subject_id: 10000032`).
2. **Date Shifting:**
   - In MIMIC-IV and PhysioNet records, clinical event timestamps have been systematically date-shifted into arbitrary future years while preserving relative chronological intervals between observations.
3. **Facial Defacing in 3D Neuroimaging:**
   - BraTS MRI volumes undergo automated skull-stripping or facial defacing to eliminate the possibility of 3D facial reconstruction from volumetric surface renderings.

---

## 3. Strict User Commitments & Prohibitions

In accordance with institutional data use agreements (PhysioNet, NIH Clinical Center, Synapse/BraTS), all developers, clinicians, and researchers utilizing MedReport AI must adhere to the following non-negotiable rules:

1. **No Re-Identification Attempts:** Users shall not attempt to establish the identity of any patient or subject whose de-identified data is included in this repository.
2. **No Unsanctioned Data Linkage:** Users shall not link, or attempt to link, any de-identified records with external databases containing identified or identifiable personal data.
3. **No Credential Bypassing:** High-tier clinical datasets (e.g., Full MIMIC-IV, BraTS Challenge Synapse repository) requiring human credentialing, CITI Program training, or signed DUAs must never be accessed via automated bypasses, proxies, or scraped mirrors.
4. **No Cross-Cohort Conflation:** Unrelated clinical cases from disparate institutions must never be conflated and presented as a single patient.

---

## 4. Human-in-the-Loop Clinical Disclaimer

AI systems in MedReport AI are classified as clinical decision-support tools and **do not constitute autonomous diagnostic devices**.

Every AI-synthesized clinical report is subject to the following mandatory notice:

```
PRELIMINARY AI-GENERATED REPORT — REQUIRES QUALIFIED CLINICIAN REVIEW.
This document was synthesized by deep learning and generative artificial intelligence algorithms.
It has not been verified by a licensed healthcare professional and must not be used as the sole
basis for medical diagnoses, therapeutic interventions, surgical planning, or medication prescription.
```

- **Preliminary Default:** Reports remain in `DRAFT` status until explicitly edited, validated, and signed by an authorized physician.
- **Audit Logging:** All modifications, approvals, and clinician signatures are recorded with immutable timestamps in the examination database.

