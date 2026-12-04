# MedReport AI — Status (v2.0)

**Date:** 2026-11-15  
**Verdict:** Accomplished **research platform** — not a cleared medical device.

## Capability Matrix

| Domain | State | Notes |
|--------|--------|------|
| Architecture | **Strong** | FastAPI + React; modular AI engines; audit log |
| CXR | **Real** | TorchXRayVision DenseNet-121 + Grad-CAM |
| MRI | **BraTS weights** | Official MONAI SegResNet BraTS 2018; single-slice → 4-ch pseudo-volume |
| ECG | **Checkpoint present** | PTB-XL-labeled file; publish metrics before clinical claims |
| Laboratory | **Real OCR** | EasyOCR + reference ranges |
| LLM reports | **Template + RAG** | LoRA adapter not shipped; deterministic path is supported |
| PDF export | **Gated** | Requires `status == APPROVED` |
| Auth / RBAC | **Available** | JWT + roles; set `AUTH_ENFORCE=true` for mandatory auth |
| Rate limits | **On** | Default 120 req / 60 s per IP |
| Data layer | **SQLite** | Cascading FKs; Postgres still recommended for multi-user |
| Evaluation docs | **Honest in updated_docs** | Do not trust older inflated metrics in legacy `docs/` |
| Regulatory | **Research only** | Not FDA/CE; no autonomous diagnosis |

## How to run (peak config)

```bash
export AUTH_ENFORCE=true
export SECRET_KEY="$(openssl rand -hex 32)"
export CORS_ORIGINS="http://127.0.0.1:5173"
uvicorn backend.app.main:app --reload --port 8000
```

Login: `POST /api/auth/login` with research accounts (see SECURITY.md).

## Remaining to “production clinical product”

1. Held-out Dice / AUROC published from your runs  
2. PostgreSQL + backups  
3. Physician validation protocol  
4. Regulatory pathway if device claims are ever intended  
