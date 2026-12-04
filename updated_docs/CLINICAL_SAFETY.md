# Clinical Safety & Limitations (v2.0)

## Intended use

MedReport AI is a **research and education prototype** for multimodal workflow demonstration and algorithm benchmarking.

It is **not**:
- A medical device
- FDA 510(k) / CE marked
- Authorized for autonomous diagnosis or treatment decisions

## Hard gates

1. **PDF export** requires report `status == APPROVED`.
2. **Approval** requires role in `{RADIOLOGIST, CARDIOLOGIST, ATTENDING_PHYSICIAN, CHIEF_MEDICAL_OFFICER}`.
3. Every health response includes a research-only disclaimer.
4. Response header `X-MedReport-Research-Only: true`.

## Uncertainty

Modality engines may set `uncertainty_flag` / `quality_adequate`. UI and reports should surface these; low-quality inputs must not be treated as definitive.

## PHI

Treat all uploaded identifiers as sensitive. Enable `AUTH_ENFORCE=true`, restrict CORS, and use HTTPS in any shared deployment. Audit log: `storage/audit_log.jsonl`.
