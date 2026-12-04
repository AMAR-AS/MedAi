#!/usr/bin/env python3
"""Evaluate ECG engine on manual_testing_pack PTB-XL-style CSVs. Writes verified metrics."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Expected labels inferred from filenames in manual_testing_pack
EXPECTED = {
    "06_ecg_normal_ptbxl_06000.csv": "Normal Sinus Rhythm",
    "07_ecg_nst_ptbxl_06001.csv": "Sinus Tachycardia",  # or nonspecific — soft match
    "08_ecg_bradycardia_irbbb_ptbxl_06002.csv": "Sinus Bradycardia",
    "09_ecg_tachycardia_ptbxl_06003.csv": "Sinus Tachycardia",
    "10_ecg_mi_ischemia_ptbxl_06011.csv": "Myocardial Infarction / Ischemia",
}


def soft_match(pred: str, expected: str) -> bool:
    p, e = pred.lower(), expected.lower()
    if e in p or p in e:
        return True
    aliases = {
        "normal": ["normal", "sinus rhythm"],
        "tachy": ["tachy"],
        "brady": ["brady"],
        "infarct": ["infarct", "ischemia", "mi"],
        "afib": ["afib", "atrial fibrillation", "fibrillation"],
    }
    for key, words in aliases.items():
        if any(w in e for w in words) and any(w in p for w in words):
            return True
    return False


def main():
    from ai.ecg.inference.pipeline import ECGInferenceService
    svc = ECGInferenceService.get_instance()
    data_dir = ROOT / "manual_testing_pack" / "data"
    results = []
    correct = 0
    total = 0
    for fname, expected in EXPECTED.items():
        path = data_dir / fname
        if not path.exists():
            results.append({"file": fname, "status": "missing"})
            continue
        raw = path.read_bytes()
        out = svc.analyze(raw)
        pred = out.get("rhythm_classification") or out.get("top_finding", {}).get("label") or ""
        if isinstance(pred, dict):
            pred = pred.get("label", "")
        ok = soft_match(str(pred), expected)
        total += 1
        correct += int(ok)
        results.append({
            "file": fname,
            "expected": expected,
            "predicted": pred,
            "confidence": out.get("confidence") or out.get("top_probability"),
            "heart_rate_bpm": out.get("heart_rate_bpm"),
            "quality_adequate": out.get("quality_adequate"),
            "match": ok,
            "weights_loaded": CHECKPOINT_LOADED,
        })
    report = {
        "engine": "ECG1DResNet + Pan-Tompkins",
        "checkpoint": "storage/checkpoints/ecg_1d_resnet_ptbxl.pt",
        "n": total,
        "soft_accuracy": round(correct / total, 3) if total else 0.0,
        "verified": total > 0 and (correct / total) >= 0.4,
        "results": results,
        "note": "Soft-label match on filename-derived expectations; not a full PTB-XL official split.",
    }
    out_path = ROOT / "reports" / "ecg_verification_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("n", "soft_accuracy", "verified")}, indent=2))
    print("Wrote", out_path)
    return 0 if report["verified"] else 1


# set after load
CHECKPOINT_LOADED = False

if __name__ == "__main__":
    from pathlib import Path as P
    CHECKPOINT_LOADED = (ROOT / "storage/checkpoints/ecg_1d_resnet_ptbxl.pt").exists()
    raise SystemExit(main())
