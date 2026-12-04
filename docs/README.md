# MedReport AI Documentation Index

Welcome to the MedReport AI documentation directory. MedReport AI is a multimodal medical diagnostic analysis and automated clinical report generation platform.

---

## 📚 Documentation Catalog

### 🏥 System Architecture & Clinical Governance
- **[System Architecture](ARCHITECTURE.md)**: Deep dive into the backend service topology, multimodal synthesis pipeline, and frontend workstation architecture.
- **[Clinical Safety & Limitations](CLINICAL_SAFETY_AND_LIMITATIONS.md)**: Regulatory positioning, Software as a Medical Device (SaMD) tiering, diagnostic limitations, contraindications, and clinical risk mitigations.
- **[Data Privacy & De-Identification](DATA_PRIVACY.md)**: HIPAA Safe Harbor compliance, biometric de-identification, and security safeguards.

### 🤖 AI Diagnostic Engines & Models
- **[Model Documentation](MODEL_DOCUMENTATION.md)**: Full technical specifications for the Chest X-Ray DenseNet-121, Brain MRI MONAI U-Net, 12-Lead ECG 1D-ResNet, and OCR/PDF Extraction engines.
- **[Model Inventory & Weights](MODEL_INVENTORY.md)**: Catalog of all neural checkpoints, model provenance, and hardware requirements.
- **[Model Evaluation Report](MODEL_EVALUATION.md)**: Quantitative evaluation results, AUROC metrics, Dice scores, and classification accuracy against official benchmarks.
- **[Full Evaluation Benchmark Report](EVALUATION_REPORT.md)**: End-to-end evaluation methodology across all diagnostic modalities.

### 📊 Benchmark Datasets & Provenance
- **[Dataset Inventory](DATASET_INVENTORY.md)**: Complete manifest of clinical datasets supported (NIH ChestX-ray14, RSNA BraTS, PhysioNet PTB-XL, PhysioNet MIMIC-IV).
- **[Dataset Download & Replication Guide](DATASET_DOWNLOAD_GUIDE.md)**: Instructions for automated and manual acquisition of authentic research benchmarks.
- **[Dataset Evaluation Guide](DATASET_EVALUATION_GUIDE.md)**: Step-by-step instructions for running quantitative evaluation pipelines on authentic datasets.
- **[Dataset Provenance & Integrity](DATASET_PROVENANCE.md)**: Cryptographic SHA-256 verification, data lineage, and tamper prevention.
- **[Dataset Verification Protocol](DATASET_VERIFICATION.md)**: Verification rules and automated integrity assertions.
- **[Dataset Licenses & Ethical Compliance](DATASET_LICENSES.md)**: Research data licenses (ODbL, PhysioNet Credentialed Data Use, Creative Commons).
- **[Dataset Sources](DATASET_SOURCES.md)**: Official repository endpoints and citation references.

### 🚀 Operations & Developer Guides
- **[Installation Guide](INSTALLATION_GUIDE.md)**: Prerequisites, Python 3.12 virtual environment setup, and frontend dependencies.
- **[Deployment Guide](DEPLOYMENT_GUIDE.md)**: Production deployment via Docker Compose, Nginx reverse proxy, and environment variable configuration.
- **[API Documentation](API_DOCUMENTATION.md)**: REST API endpoint reference, request/response schemas, and OpenAPI/Swagger documentation.

---

## 🛠️ Quick Commands

```bash
# Run automated dataset acquisition (PTB-XL, MIMIC-IV demo, NIH X-Ray metadata)
python scripts/acquire_authentic_datasets.py

# Run all unit and integration test suites
pytest tests/ -v

# Start complete system via Docker Compose
docker compose up --build
```

