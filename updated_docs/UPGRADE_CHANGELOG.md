# Upgrade Changelog — Peak Quality Pass (2026-11-15)

## Code

- MRI: official **MONAI BraTS 2018 SegResNet** weights integrated (`brats_segresnet` mode).
- PDF: **hard gate** — only `APPROVED` reports export.
- Auth: `require_write_role`, `require_clinician_approval_role`, optional `AUTH_ENFORCE`.
- Rate limiting middleware + security headers.
- Health endpoint: honest modality status map.
- DB FKs: `ondelete=CASCADE` on examination/patient links.
- Reports API: audit on edit/approve/export; null-safe patient PDF fields.

## Docs

- New authoritative set under `updated_docs/` (this folder).
- Legacy `docs/` retained for comparison; treat `updated_docs/` as source of truth for v2.0.

## Not in this pass (still open)

- PostgreSQL migration
- Full multi-modal NIfTI UI uploader UX
- Published held-out metrics scripts as CI gates
- Frontend auth login screen (API ready)
- Working LoRA adapter weights for LLM

## Phase complete (2026-11-15 evening)

- ECG verification script: `scripts/evaluate_ecg.py` → `reports/ecg_verification_report.json`
- Held-out CI metrics: `scripts/evaluate_all.py` → `reports/held_out_metrics_ci.json`
- PostgreSQL: `docker-compose.yml` db service + Alembic `backend/alembic/` + `infra/backup_postgres.sh`
- Frontend: LoginModal, auth.js, ModalityBadges, Navbar session, MRI NIfTI accept types
- LLM: optional LoRA only when config **and** weights exist (`ai/llm/OPTIONAL_LORA.md`)
- Pytest: `tests/conftest.py`, `tests/test_smoke_health_and_auth.py`, `.github/workflows/ci.yml`
