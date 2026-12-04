# Secure API Flow (v2.0)

```bash
# 1. Login
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"dr_smith","password":"Radiology2026!"}' | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# 2. Demo case
curl -s -X POST http://127.0.0.1:8000/api/examinations/demo/load-case/case_04 \
  -H "Authorization: Bearer $TOKEN" | tee case.json

# 3. Approve (use report id from case.json)
curl -s -X POST http://127.0.0.1:8000/api/reports/REPORT_ID/approve \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"approved_by":"Dr. Sarah Smith, MD"}'

# 4. PDF (fails if not APPROVED)
curl -s -o out.pdf -H "Authorization: Bearer $TOKEN" \
  http://127.0.0.1:8000/api/reports/REPORT_ID/export-pdf
```

Health: `GET /api/health` — check `modalities.brain_mri.status` and `auth_enforce`.
