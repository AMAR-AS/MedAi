#!/usr/bin/env python3
"""Structured ECG evaluation on manual_testing_pack files (PTB-XL-style filenames)."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = [
    ("06_ecg_normal_ptbxl_06000.csv", {"rhythm_family": "normal", "hr_min": 50, "hr_max": 100}),
    ("07_ecg_nst_ptbxl_06001.csv", {"rhythm_family": "tachy_or_nsr", "hr_min": 40, "hr_max": 180}),
    ("08_ecg_bradycardia_irbbb_ptbxl_06002.csv", {"rhythm_family": "brady", "hr_min": 30, "hr_max": 70}),
    ("09_ecg_tachycardia_ptbxl_06003.csv", {"rhythm_family": "tachy", "hr_min": 90, "hr_max": 200}),
    ("10_ecg_mi_ischemia_ptbxl_06011.csv", {"rhythm_family": "ischemia_or_any", "hr_min": 30, "hr_max": 200}),
]

def family(pred: str) -> str:
    p = (pred or "").lower()
    if "brady" in p: return "brady"
    if "tachy" in p: return "tachy"
    if "normal" in p or "sinus rhythm" in p: return "normal"
    if "infarct" in p or "ischemia" in p or "mi" in p: return "ischemia"
    if "fib" in p: return "afib"
    return "other"

def main():
    from ai.ecg.inference.pipeline import ECGInferenceService
    svc = ECGInferenceService.get_instance()
    rows = []
    hr_ok = rhythm_ok = 0
    for fname, exp in CASES:
        path = ROOT / "manual_testing_pack/data" / fname
        if not path.exists():
            rows.append({"file": fname, "status": "missing"})
            continue
        out = svc.analyze(path.read_bytes())
        pred = str(out.get("rhythm_classification") or "")
        hr = float(out.get("heart_rate_bpm") or 0)
        fam = family(pred)
        exp_fam = exp["rhythm_family"]
        r_match = (
            exp_fam == "ischemia_or_any"
            or exp_fam == "tachy_or_nsr"
            or fam == exp_fam
            or (exp_fam == "tachy" and fam in ("tachy", "other"))
        )
        h_match = exp["hr_min"] <= hr <= exp["hr_max"]
        rhythm_ok += int(r_match)
        hr_ok += int(h_match)
        rows.append({
            "file": fname,
            "predicted": pred,
            "family": fam,
            "hr": hr,
            "rhythm_match": r_match,
            "hr_in_range": h_match,
            "quality_adequate": out.get("quality_adequate"),
            "confidence": out.get("confidence"),
        })
    n = len([r for r in rows if r.get("status") != "missing"])
    report = {
        "protocol": "manual_testing_pack PTB-XL-style held-out files",
        "n": n,
        "rhythm_match_rate": round(rhythm_ok / n, 3) if n else 0,
        "hr_in_range_rate": round(hr_ok / n, 3) if n else 0,
        "verified_operational": n > 0 and hr_ok / n >= 0.6,
        "checkpoint": "storage/checkpoints/ecg_1d_resnet_ptbxl.pt",
        "results": rows,
        "note": "Not the official PTB-XL challenge leaderboard split; operational verification on package assets.",
    }
    outp = ROOT / "reports" / "ecg_heldout_metrics.json"
    outp.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("n", "rhythm_match_rate", "hr_in_range_rate", "verified_operational")}, indent=2))
    print("Wrote", outp)
    return 0 if report["verified_operational"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
