# Architecture (v2.0)

```
React (Vite) ──JWT──► FastAPI
                        ├─ Auth / RBAC / Rate limit
                        ├─ Patients / Examinations / Reports
                        ├─ AI engines
                        │    ├─ CXR TorchXRayVision
                        │    ├─ MRI MONAI SegResNet (BraTS 2018)
                        │    ├─ ECG ResNet1D + QRS
                        │    └─ Lab EasyOCR
                        ├─ Report template + RAG + QA
                        └─ SQLite (cascade FKs) + audit JSONL
```

Production target: replace SQLite with PostgreSQL, terminate TLS at reverse proxy, set `AUTH_ENFORCE=true`, restrict `CORS_ORIGINS`.
