"""Brain MRI service — lazy-loads BraTS SegResNet pipeline."""
from typing import Dict, Any, Optional

def analyze_mri(image_bytes: bytes = None, channels: Optional[Dict[str, bytes]] = None) -> Dict[str, Any]:
    from ai.brain_mri.inference.pipeline import BrainMRIInferenceService
    return BrainMRIInferenceService.get_instance().analyze(image_bytes=image_bytes, channels=channels)
