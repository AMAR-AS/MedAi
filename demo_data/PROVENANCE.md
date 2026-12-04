# MedReport AI Demo Data Provenance (Sanitized)

All demonstration cases in `demo_data/cases/` are grounded in genuine clinical research datasets.
Zero synthetic PDFs, fabricated ECG curves, or geometric ellipse MRI drawings are present.
Per MedReport AI clinical linkage rules, distinct datasets are not conflated into fictional multimodal individuals.

| Case Directory | Modality | Authentic Research Source | Clinical Identifier | Pathology / Focus |
| :--- | :--- | :--- | :--- | :--- |
| `case_01_pneumonia` | Chest Radiography | NIH ChestX-ray14 | Patient 27426 (`00027426_000.png`) | Thoracic Radiography (NIH Ground Truth) |
| `case_02_brain_tumor` | Clinical Laboratory | PhysioNet MIMIC-IV Demo v2.2 | Subject `10002428` (`labevents.csv`) | Inpatient Clinical Chemistry & Hematology |
| `case_03_cardiac_arrhythmia` | 12-Lead ECG | PhysioNet PTB-XL v1.0.3 | Record `06000_lr` (WFDB Lead II) | 12-Lead Electrocardiography Benchmark |
| `case_04_full_multimodal` | Chest Radiography | NIH ChestX-ray14 | Patient 1 (`00000001_000.png`) | Radiographic Cardiomegaly Assessment |
