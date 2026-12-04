"""
MedReport AI — Reusable Dataset Acquisition & Verification Utilities
Provides core functions for secure downloads, disk space verification,
cryptographic hashing, audit logging, and manifest persistence.
"""

import os
import sys
import json
import shutil
import hashlib
import logging
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("medreport.datasets")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
REAL_DATASETS_DIR = DATASETS_DIR / "real"
MANIFESTS_DIR = DATASETS_DIR / "manifests"
DOWNLOAD_LOG_PATH = MANIFESTS_DIR / "download_log.json"
MANIFEST_PATH = MANIFESTS_DIR / "dataset_manifest.json"
ROOT_MANIFEST_PATH = PROJECT_ROOT / "DATASET_MANIFEST.json"
CHECKSUMS_CSV_PATH = MANIFESTS_DIR / "file_checksums.csv"
VERIFICATION_REPORT_PATH = MANIFESTS_DIR / "verification_report.json"

MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
REAL_DATASETS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_HEADERS = {
    "User-Agent": "MedReport-AI-Medical-Research-Platform/1.0 (Windows NT 10.0; Win64; x64)"
}


def check_disk_space(required_gb: float = 1.0, target_path: Optional[Path] = None) -> bool:
    """
    Verifies that sufficient free storage space exists on the destination drive
    prior to initiating medical dataset acquisition.
    """
    target = target_path or PROJECT_ROOT
    try:
        usage = shutil.disk_usage(str(target))
        free_gb = usage.free / (1024 ** 3)
        if free_gb < required_gb:
            logger.error(
                f"Insufficient disk space on {target.drive or target}: "
                f"{free_gb:.2f} GB free, {required_gb:.2f} GB required."
            )
            return False
        logger.info(f"Disk space check passed: {free_gb:.2f} GB free on {target.drive or 'volume'}.")
        return True
    except Exception as e:
        logger.warning(f"Unable to query disk space: {e}. Assuming adequate space.")
        return True


def calculate_sha256(filepath: Path) -> str:
    """
    Computes cryptographic SHA-256 hash for an authentic medical file.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"File not found for checksum calculation: {filepath}")
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def append_checksum_record(filepath: Path, dataset_name: str, expected_sha: Optional[str] = None) -> str:
    """
    Appends a calculated SHA-256 record to datasets/manifests/file_checksums.csv.
    """
    actual_sha = calculate_sha256(filepath)
    rel_path = filepath.relative_to(PROJECT_ROOT).as_posix()
    file_size = filepath.stat().st_size
    now_utc = datetime.now(timezone.utc).isoformat()

    file_exists = CHECKSUMS_CSV_PATH.exists()
    with open(CHECKSUMS_CSV_PATH, "a", encoding="utf-8") as f:
        if not file_exists or CHECKSUMS_CSV_PATH.stat().st_size == 0:
            f.write("timestamp_utc,dataset,relative_path,file_size_bytes,sha256,verified_against_official\n")
        verified_str = "YES" if (expected_sha and actual_sha.lower() == expected_sha.lower()) else ("NO" if expected_sha else "UNCHECKED")
        f.write(f'"{now_utc}","{dataset_name}","{rel_path}",{file_size},"{actual_sha}","{verified_str}"\n')

    return actual_sha


def log_download_event(event: Dict[str, Any]):
    """
    Persists download events to datasets/manifests/download_log.json.
    """
    log_data: List[Dict[str, Any]] = []
    if DOWNLOAD_LOG_PATH.exists():
        try:
            with open(DOWNLOAD_LOG_PATH, "r", encoding="utf-8") as f:
                log_data = json.load(f)
        except Exception:
            log_data = []

    # Update existing event with same filename or append
    dest_path = event.get("destination_file")
    updated = False
    for i, e in enumerate(log_data):
        if e.get("destination_file") == dest_path:
            log_data[i] = event
            updated = True
            break
    if not updated:
        log_data.append(event)

    with open(DOWNLOAD_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)


def safe_download_file(
    url: str,
    dest_path: Path,
    dataset_name: str,
    dataset_version: str,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    overwrite: bool = False,
    min_bytes: int = 1
) -> bool:
    """
    Downloads a single medical file using safe HTTP handling, error logging,
    resumption check, and disk space protection. Never exposes credentials.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if already present and valid
    if dest_path.exists() and not overwrite:
        current_size = dest_path.stat().st_size
        if current_size >= min_bytes:
            if expected_size and current_size != expected_size:
                logger.warning(f"File {dest_path.name} exists with size {current_size} != expected {expected_size}. Re-downloading.")
            else:
                current_sha = calculate_sha256(dest_path)
                if expected_sha256 and current_sha.lower() != expected_sha256.lower():
                    logger.warning(f"File {dest_path.name} checksum mismatch. Re-downloading.")
                else:
                    logger.info(f"[CACHE] {dest_path.name} already verified ({current_size} bytes).")
                    log_download_event({
                        "dataset": dataset_name,
                        "version": dataset_version,
                        "source_url": url.split("?")[0],
                        "destination_file": dest_path.relative_to(PROJECT_ROOT).as_posix(),
                        "file_size_bytes": current_size,
                        "sha256": current_sha,
                        "status": "CACHE_HIT",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat()
                    })
                    append_checksum_record(dest_path, dataset_name, expected_sha256)
                    return True

    # Pre-download disk space check (at least 0.5 GB free)
    if not check_disk_space(required_gb=0.5, target_path=dest_path.parent):
        log_download_event({
            "dataset": dataset_name,
            "version": dataset_version,
            "source_url": url.split("?")[0],
            "destination_file": dest_path.relative_to(PROJECT_ROOT).as_posix(),
            "status": "FAILED_INSUFFICIENT_DISK_SPACE",
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        })
        return False

    req_headers = DEFAULT_HEADERS.copy()
    if headers:
        req_headers.update(headers)

    logger.info(f"[DOWNLOAD] Fetching {dest_path.name} from {url.split('?')[0]}...")
    req = urllib.request.Request(url, headers=req_headers)

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=60) as response, open(tmp_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)

        # Atomic move after successful complete download
        if tmp_path.exists():
            if dest_path.exists():
                dest_path.unlink()
            tmp_path.rename(dest_path)

        file_size = dest_path.stat().st_size
        actual_sha = calculate_sha256(dest_path)

        if expected_size and file_size != expected_size:
            logger.error(f"[SIZE MISMATCH] {dest_path.name}: got {file_size}, expected {expected_size}")
            dest_path.unlink(missing_ok=True)
            return False

        if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
            logger.error(f"[CHECKSUM MISMATCH] {dest_path.name}: got {actual_sha}, expected {expected_sha256}")
            dest_path.unlink(missing_ok=True)
            return False

        logger.info(f"[SUCCESS] Downloaded {dest_path.name} ({file_size} bytes, SHA-256: {actual_sha[:12]}...).")

        log_download_event({
            "dataset": dataset_name,
            "version": dataset_version,
            "source_url": url.split("?")[0],
            "destination_file": dest_path.relative_to(PROJECT_ROOT).as_posix(),
            "file_size_bytes": file_size,
            "sha256": actual_sha,
            "status": "DOWNLOADED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        })
        append_checksum_record(dest_path, dataset_name, expected_sha256)
        return True

    except urllib.error.HTTPError as e:
        logger.error(f"[HTTP ERROR] Code {e.code} for {url.split('?')[0]}: {e.reason}")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        log_download_event({
            "dataset": dataset_name,
            "version": dataset_version,
            "source_url": url.split("?")[0],
            "destination_file": dest_path.relative_to(PROJECT_ROOT).as_posix(),
            "status": f"HTTP_ERROR_{e.code}",
            "error_detail": str(e.reason),
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        })
        return False
    except Exception as e:
        logger.error(f"[DOWNLOAD ERROR] Failed to fetch {dest_path.name}: {e}")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        log_download_event({
            "dataset": dataset_name,
            "version": dataset_version,
            "source_url": url.split("?")[0],
            "destination_file": dest_path.relative_to(PROJECT_ROOT).as_posix(),
            "status": "DOWNLOAD_FAILED",
            "error_detail": str(e),
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        })
        return False


def load_dataset_manifest() -> Dict[str, Any]:
    """Loads the canonical manifest."""
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "manifest_version": "1.0.0",
        "last_updated_utc": datetime.now(timezone.utc).isoformat(),
        "storage_root": "datasets/real",
        "datasets": {}
    }


def save_dataset_manifest(manifest: Dict[str, Any]):
    """Persists canonical manifest to manifests/ and root."""
    manifest["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(ROOT_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def save_verification_report(dataset_key: str, report: Dict[str, Any]):
    """Saves verification result in datasets/manifests/verification_report.json."""
    full_report: Dict[str, Any] = {}
    if VERIFICATION_REPORT_PATH.exists():
        try:
            with open(VERIFICATION_REPORT_PATH, "r", encoding="utf-8") as f:
                full_report = json.load(f)
        except Exception:
            full_report = {}

    full_report[dataset_key] = report
    full_report["last_verification_utc"] = datetime.now(timezone.utc).isoformat()

    with open(VERIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

