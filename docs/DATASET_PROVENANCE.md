# Dataset Provenance, Attribution & Data Use Licenses
**Platform:** MedReport AI Research Platform  
**Standard:** Complete Institutional Provenance, Academic Attribution, and Strict Zero-Synthetic Isolation

---

## 1. Provenance Registry & Source Citations

MedReport AI integrates genuine clinical research datasets from legitimate academic and medical research sources. Below is the official provenance record and academic citation framework for each incorporated benchmark:

### A. PTB-XL ECG Benchmark (12-Lead Electrocardiography)

- **Dataset Identifier:** `ptb_xl` (v1.0.3)
- **Host Institution:** PhysioNet / Physikalisch-Technische Bundesanstalt (PTB) & Charité – Universitätsmedizin Berlin, Germany.
- **Official URL:** https://physionet.org/content/ptb-xl/1.0.3/
- **Data License:** Open Data Commons Public Domain Dedication and License (ODC-By 1.0).
- **Academic Citations:**
  1. Wagner, P., Strodthoff, N., Bousseljot, R. D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data, 7(1), 154.
  2. Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., Mietus, J. E., Moody, G. B., Peng, C. K., & Stanley, H. E. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals*. Circulation, 101(23), e215-e220.

---

### B. MIMIC-IV Demo v2.2 (Clinical Laboratory Observations)

- **Dataset Identifier:** `mimic_iv_demo` (v2.2)
- **Host Institution:** PhysioNet / Beth Israel Deaconess Medical Center (BIDMC) & MIT Laboratory for Computational Physiology, Cambridge, MA, USA.
- **Official URL:** https://physionet.org/content/mimic-iv-demo/2.2/
- **Data License:** PhysioNet Open Access Demo License (Subject to PhysioNet Data Use Guidelines).
- **Academic Citations:**
  1. Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). *MIMIC-IV-Demo: De-identified clinical database for intensive care*. PhysioNet. https://doi.org/10.13026/0m7s-wb65.
  2. Goldberger, A. L., et al. (2000). *PhysioNet: Components of a new research resource for complex physiologic signals*. Circulation, 101(23), e215-e220.

---

### C. NIH ChestX-ray14 (Radiology Benchmark)

- **Dataset Identifier:** `nih_chest_xray` (Release 2020)
- **Host Institution:** National Institutes of Health (NIH) Clinical Center, Bethesda, MD, USA.
- **Official Box Repository:** https://nihcc.app.box.com/v/ChestXray-NIHCC
- **Google Cloud Public Access:** `https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest`
- **Data License:** Public Research Access License with Attribution Requirement.
- **Academic Citation:**
  1. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*. IEEE CVPR 2017, pp. 3462-3471.

---

### D. BraTS 2024 (Glioma Multi-Parametric MRI)

- **Dataset Identifier:** `brats_2024` (Release 2024)
- **Host Institution:** Radiological Society of North America (RSNA), American Society of Neuroradiology (ASNR), and MICCAI Society.
- **Synapse ID:** `syn53708249` (https://www.synapse.org/Synapse:syn53708249)
- **Data License:** Synapse BraTS Challenge Data Use Agreement (Restricted Academic / Non-Commercial Research).
- **Academic Citations:**
  1. Baid, U., et al. (2024). *The RSNA-ASNR-MICCAI BraTS 2024 Benchmark on Brain Tumor Segmentation and Synthesis*. arXiv preprint.
  2. Bakas, S., et al. (2017). *Advancing The Cancer Genome Atlas glioma analysis with pre-computed calculations and computerized labels*. Scientific Data, 4, 170117.

---

## 2. Prohibition of Cross-Cohort Patient Conflation

A fundamental principle of clinical data integrity in MedReport AI is the prohibition of cross-cohort patient conflation:
- **PTB-XL** subjects are distinct cardiac outpatients/inpatients from Germany.
- **MIMIC-IV** subjects are ICU/emergency admissions from Beth Israel Deaconess in Boston.
- **NIH ChestX-ray14** subjects are thoracic radiology outpatients/inpatients in Maryland.
- **BraTS 2024** subjects are multi-institutional neuro-oncology MRI patients.

**MedReport AI strictly prohibits combining an NIH X-ray, BraTS MRI, PTB-XL ECG, and MIMIC lab observation into an invented composite patient.**
This is programmatically enforced by `ai/shared/provenance_guard.py` (`assert_patient_linkage_permitted`) and `backend/app/services/multimodal_service.py`: when unlinked cross-cohort modalities are uploaded, cross-modal clinical inference is disabled and the correlation report explicitly notes: `UNLINKED_DISPARATE_DATASETS`.

---

## 3. Synthetic Data Quarantine & Audit Trail

All legacy simulated medical fixtures (e.g. PIL-drawn radiographs, FPDF-generated PDF invoices, simulated sine-wave ECG signals) have been permanently quarantined from active application pathways:

- **Quarantine Directory:** `storage/backups/legacy_testing_assets/`
- **Quarantined Components:**
  - `storage/backups/legacy_testing_assets/manual_testing_pack_synthetic/`
  - `storage/backups/legacy_testing_assets/demo_data_cases_synthetic/`
- **Software Unit Test Fixtures:**
  Isolated exclusively to `tests/fixtures/synthetic/` and explicitly marked as non-clinical unit test mocks. They are completely excluded from clinical model evaluation.

