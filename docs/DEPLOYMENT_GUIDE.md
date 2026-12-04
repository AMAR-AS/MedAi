# MedReport AI — Production Deployment Guide

## 1. Production Architecture Overview

MedReport AI is structured as a cloud-native microservices architecture designed for deployment within hospital on-premise infrastructure, private cloud virtual networks (VPC), or HIPAA/SOC2-compliant environments.

```
                     +---------------------------------------+
                     |    Load Balancer / Reverse Proxy      |
                     |         (Nginx / Traefik / Caddy)     |
                     +-------------------+-------------------+
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
         +---------------------+                   +---------------------+
         | React 19 Frontend   |                   | FastAPI AI Backend  |
         | Container (:80)     |                   | Container (:8000)   |
         +---------------------+                   +----------+----------+
                                                              │
                                      ┌───────────────────────┴───────────────────────┐
                                      ▼                                               ▼
                           +----------------------+                       +-----------------------+
                           | PostgreSQL / SQLite  |                       | Hosted GPU Microserv  |
                           | Audit & Reports DB   |                       | Qwen3-4B LoRA (:8080) |
                           +----------------------+                       +-----------------------+
```

---

## 2. Docker & Containerized Orchestration

### 2.1 Backend Dockerfile (`infra/Dockerfile.backend`)
```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

### 2.2 Docker Compose Multi-Container Orchestration (`docker-compose.yml`)
```yaml
version: '3.8'

services:
  backend:
    build:
      context: .
      dockerfile: infra/Dockerfile.backend
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=sqlite:////app/storage/medreport.db
      - QWEN_REMOTE_ENDPOINT=${QWEN_REMOTE_ENDPOINT:-}
      - JWT_SECRET_KEY=${JWT_SECRET_KEY:-medreport-super-secure-production-key}
      - ENVIRONMENT=production
    volumes:
      - ./storage:/app/storage
      - ./datasets/real:/app/datasets/real
    restart: always

  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    ports:
      - "80:80"
    depends_on:
      - backend
    restart: always
```

---

## 3. Environment Variables Configuration

Create a production `.env` file in the project root:

```ini
# Core Configuration
ENVIRONMENT=production
DEBUG=false
ALLOWED_ORIGINS=https://medreport.hospital.org,http://localhost:5173

# Database & Storage
DATABASE_URL=sqlite:///./storage/medreport.db
STORAGE_ROOT=./storage

# Security & Authentication
JWT_SECRET_KEY=generate-a-strong-random-64-character-hex-string
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=480

# Generative AI Execution Router
# Leave blank to use local deterministic fallback, or provide hosted GPU URL:
QWEN_REMOTE_ENDPOINT=https://gpu-inference.internal.hospital.org/v1/generate-report

# Modality Engines
TORCH_NUM_THREADS=4
MONAI_DATA_DIRECTORY=./datasets/real/brain_mri
PTBXL_DATA_DIRECTORY=./datasets/real/ecg/PTB_XL
```

---

## 4. Hardware Sizing & Scaling Guidelines

| Component | Minimum Spec (CPU Dev) | Recommended Spec (Hospital Inpatient) | Enterprise High-Throughput |
| :--- | :--- | :--- | :--- |
| **Backend CPU** | 4 Cores | 8 Cores (e.g. Xeon Silver / AMD EPYC) | 16+ Cores |
| **RAM** | 16 GB DDR4/DDR5 | 32 GB DDR5 | 64 GB ECC |
| **GPU Acceleration** | None (CPU Fallback) | 1x NVIDIA RTX 4000 / A4000 (16 GB) | 1x NVIDIA A10G / L4 (24 GB) |
| **Storage** | 30 GB SSD | 100 GB NVMe | 500 GB NVMe RAID |
| **Throughput** | 2-4 req/min | 25-50 req/min | 200+ req/min |

---

## 5. Security, Audit Logging & Compliance

1. **De-Identification Enforcement:** Ensure all imaging DICOM metadata and clinical waveforms undergo automated PHI striping prior to pipeline ingestion.
2. **Audit Logging:** Every report draft generation, clinical modification, QA validation score, and electronic sign-off is logged immutably with clinician license and SHA-256 signature digests in `medreport.db`.
3. **Sealed PDF Watermarking:** All generated PDFs are stamped with the mandatory preliminary decision-support disclaimer:
   `PRELIMINARY AI-GENERATED REPORT — REQUIRES QUALIFIED CLINICIAN REVIEW`.

