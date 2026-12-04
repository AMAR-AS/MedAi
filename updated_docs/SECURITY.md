# Security Model (v2.0)

## Environment variables

| Variable | Purpose | Production |
|----------|---------|------------|
| `SECRET_KEY` | JWT signing | **Required** strong random value |
| `AUTH_ENFORCE` | `true` = no anonymous demo user | **true** |
| `CORS_ORIGINS` | Allowed frontends | Explicit origins only |
| `RATE_LIMIT_REQUESTS` | Max requests / window | Default 120 |
| `RATE_LIMIT_WINDOW_SEC` | Window seconds | Default 60 |
| `CLINICIAN_*_PASSWORD` | Override seed passwords | Set unique passwords |

## Roles

| Role | Write clinical data | Approve reports | Export PDF |
|------|---------------------|-----------------|------------|
| RADIOLOGIST | Yes | Yes | Yes (if approved) |
| CARDIOLOGIST | Yes | Yes | Yes |
| ATTENDING / CMO | Yes | Yes | Yes |
| CLINICAL_RESEARCHER | Yes | **No** | Yes (if approved) |

## Seed research accounts (change in production)

- `dr_smith` / `Radiology2026!` → RADIOLOGIST  
- `dr_chen` / `Cardiology2026!` → CARDIOLOGIST  
- `researcher_jane` / `Research2026!` → CLINICAL_RESEARCHER  

## Audit actions

`USER_LOGIN`, `REPORT_EDITED`, `REPORT_APPROVED`, `REPORT_PDF_EXPORTED`, plus examination/patient events where instrumented.
