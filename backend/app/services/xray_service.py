"""Chest X-Ray service — lazy-loads TorchXRayVision pipeline."""
from typing import Dict, Any

def analyze_xray(image_bytes: bytes) -> Dict[str, Any]:
    from ai.chest_xray.inference.pipeline import ChestXRayInferenceService
    return ChestXRayInferenceService.get_instance().analyze(image_bytes)
