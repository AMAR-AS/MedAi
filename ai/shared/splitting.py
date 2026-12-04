"""
Patient-Level Dataset Splitting & Leakage Verification Utility
Ensures zero data leakage across train, validation, and test splits.
"""

import hashlib
import random
from typing import List, Dict, Any, Tuple, Set

def patient_level_split(
    records: List[Dict[str, Any]],
    patient_key: str = "patient_key",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Groups records by patient_key and assigns all records for a given patient
    exclusively to one split (train, validation, or test) to strictly prevent
    cross-split patient leakage.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"
    
    # 1. Collect unique patient keys
    patient_to_records: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        pkey = str(rec.get(patient_key, "unknown"))
        if pkey not in patient_to_records:
            patient_to_records[pkey] = []
        patient_to_records[pkey].append(rec)
        
    unique_patients = sorted(list(patient_to_records.keys()))
    rng = random.Random(random_seed)
    rng.shuffle(unique_patients)
    
    n_patients = len(unique_patients)
    n_train = int(round(n_patients * train_ratio))
    n_val = int(round(n_patients * val_ratio))
    
    train_patients = set(unique_patients[:n_train])
    val_patients = set(unique_patients[n_train:n_train + n_val])
    test_patients = set(unique_patients[n_train + n_val:])
    
    # Fallback if rounding left test empty with small datasets
    if not test_patients and unique_patients:
        test_patients = {unique_patients[-1]}
        train_patients.discard(unique_patients[-1])
        val_patients.discard(unique_patients[-1])
        
    train_split: List[Dict[str, Any]] = []
    val_split: List[Dict[str, Any]] = []
    test_split: List[Dict[str, Any]] = []
    
    for pkey, p_records in patient_to_records.items():
        if pkey in train_patients:
            for r in p_records:
                r_copy = dict(r)
                r_copy["split"] = "train"
                train_split.append(r_copy)
        elif pkey in val_patients:
            for r in p_records:
                r_copy = dict(r)
                r_copy["split"] = "validation"
                val_split.append(r_copy)
        else:
            for r in p_records:
                r_copy = dict(r)
                r_copy["split"] = "test"
                test_split.append(r_copy)
                
    return train_split, val_split, test_split

def verify_zero_data_leakage(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    patient_key: str = "patient_key"
) -> Dict[str, Any]:
    """
    Verifies that patient sets across train, val, and test are completely disjoint.
    Returns status and diagnostic details.
    """
    train_pts = {str(r.get(patient_key)) for r in train_records if r.get(patient_key)}
    val_pts = {str(r.get(patient_key)) for r in val_records if r.get(patient_key)}
    test_pts = {str(r.get(patient_key)) for r in test_records if r.get(patient_key)}
    
    train_val_overlap = train_pts.intersection(val_pts)
    train_test_overlap = train_pts.intersection(test_pts)
    val_test_overlap = val_pts.intersection(test_pts)
    
    has_leakage = bool(train_val_overlap or train_test_overlap or val_test_overlap)
    
    return {
        "zero_leakage_verified": not has_leakage,
        "train_patient_count": len(train_pts),
        "val_patient_count": len(val_pts),
        "test_patient_count": len(test_pts),
        "train_record_count": len(train_records),
        "val_record_count": len(val_records),
        "test_record_count": len(test_records),
        "train_val_overlap": list(train_val_overlap),
        "train_test_overlap": list(train_test_overlap),
        "val_test_overlap": list(val_test_overlap)
    }

