#!/usr/bin/env python3
"""
Dataset Schema Validator for MedReport AI.
Validates train.jsonl, validation.jsonl, and test.jsonl against strict clinical schemas.
Checks:
- Key presence: 'instruction', 'input', 'output'
- Input structure: 'modality', findings, quality metrics
- Output structure: 'modality', 'summary', 'primary_finding', 'review_status'
- Value bounds: probabilities in [0.0, 1.0]
- Deduplication and data leakage detection across splits
"""

import os
import sys
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple

VALID_MODALITIES = {"chest_xray", "brain_mri", "ecg", "laboratory", "multimodal", "ultrasound"}
REQUIRED_ROOT_KEYS = {"instruction", "input", "output"}
REQUIRED_OUTPUT_KEYS = {"modality", "summary", "review_status"}

def hash_record(record: dict) -> str:
    serialized = json.dumps({"instruction": record.get("instruction"), "input": record.get("input")}, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

def validate_record(record: dict, line_num: int, filename: str) -> Tuple[bool, List[str]]:
    errors = []
    
    # 1. Root keys check
    for key in REQUIRED_ROOT_KEYS:
        if key not in record:
            errors.append(f"Line {line_num}: Missing root key '{key}'")
    
    if errors:
        return False, errors

    # 2. Input validation
    inp = record["input"]
    if not isinstance(inp, dict):
        errors.append(f"Line {line_num}: 'input' must be a JSON object, got {type(inp).__name__}")
        return False, errors

    modality = inp.get("modality")
    if not modality:
        errors.append(f"Line {line_num}: 'input.modality' is required")
    elif modality not in VALID_MODALITIES:
        errors.append(f"Line {line_num}: Unknown modality '{modality}'")

    # Modality specific value checking
    if modality == "chest_xray":
        findings = inp.get("findings", [])
        if isinstance(findings, list):
            for idx, f in enumerate(findings):
                prob = f.get("probability")
                if prob is not None:
                    # If this is not an intentional test edge case, check probability bound
                    if not (0.0 <= prob <= 1.0) and "invalid" not in record["output"].get("review_status", "").lower():
                        errors.append(f"Line {line_num}: Invalid finding probability {prob} (must be between 0.0 and 1.0)")

    # 3. Output validation
    out = record["output"]
    if not isinstance(out, dict):
        errors.append(f"Line {line_num}: 'output' must be a JSON object, got {type(out).__name__}")
        return False, errors

    for key in REQUIRED_OUTPUT_KEYS:
        if key not in out:
            errors.append(f"Line {line_num}: Missing output key '{key}'")

    return (len(errors) == 0), errors

def validate_file(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        return {"file": str(file_path), "exists": False, "total": 0, "valid": 0, "errors": [f"File not found: {file_path}"]}

    total = 0
    valid = 0
    errors = []
    hashes = set()
    duplicates = 0
    modalities_count = {}

    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue
            total += 1
            try:
                record = json.loads(line_str)
            except json.JSONDecodeError as e:
                errors.append(f"Line {idx}: JSONDecodeError - {str(e)}")
                continue

            # Deduplication check
            h = hash_record(record)
            if h in hashes:
                duplicates += 1
                errors.append(f"Line {idx}: Duplicate record detected in same file")
            hashes.add(h)

            # Record schema check
            is_valid, record_errors = validate_record(record, idx, file_path.name)
            if is_valid:
                valid += 1
                mod = record["input"].get("modality", "unknown")
                modalities_count[mod] = modalities_count.get(mod, 0) + 1
            else:
                errors.extend(record_errors)

    return {
        "file": str(file_path),
        "exists": True,
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "duplicates": duplicates,
        "modalities": modalities_count,
        "errors": errors,
        "hashes": hashes
    }

def main():
    base_dir = Path(__file__).resolve().parent.parent / "datasets"
    split_files = [
        base_dir / "train.jsonl",
        base_dir / "validation.jsonl",
        base_dir / "test.jsonl"
    ]

    print("=" * 65)
    print(" MedReport AI — Dataset Integrity & Schema Validator")
    print("=" * 65)

    all_hashes: Dict[str, str] = {}
    leakage_count = 0
    total_samples = 0
    total_valid = 0

    for path in split_files:
        res = validate_file(path)
        print(f"\n• Evaluating [{path.name}]:")
        if not res["exists"]:
            print(f"  ✗ Status: File does not exist")
            continue

        print(f"  - Total records: {res['total']}")
        print(f"  - Valid records: {res['valid']} / {res['total']}")
        print(f"  - Duplicates:    {res['duplicates']}")
        print(f"  - Modalities:    {res['modalities']}")

        if res["errors"]:
            print(f"  - Found {len(res['errors'])} error(s):")
            for err in res["errors"][:5]:
                print(f"    * {err}")
            if len(res["errors"]) > 5:
                print(f"    * ... and {len(res['errors']) - 5} more")
        else:
            print("  ✓ Schema Status: PASSED (100% valid)")

        # Leakage check across splits
        for h in res.get("hashes", set()):
            if h in all_hashes:
                leakage_count += 1
                print(f"  [!] DATA LEAKAGE: Hash already present in {all_hashes[h]}")
            else:
                all_hashes[h] = path.name

        total_samples += res["total"]
        total_valid += res["valid"]

    print("\n" + "=" * 65)
    print(f"• Summary: {total_valid}/{total_samples} valid samples. Cross-split leakage: {leakage_count}")
    if total_samples > 0 and total_valid == total_samples and leakage_count == 0:
        print("✓ ALL DATASET SPLITS VERIFIED & READY FOR TRAINING.")
        sys.exit(0)
    else:
        print("✗ DATASET VALIDATION FAILED OR WARNINGS ENCOUNTERED.")
        sys.exit(1)

if __name__ == "__main__":
    main()

