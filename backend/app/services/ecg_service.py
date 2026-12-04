"""ECG service — lazy-loads ResNet1D pipeline."""
from typing import Dict, Any, Union, List
import numpy as np

def analyze_ecg(signal_input: Union[bytes, str, List[float], "np.ndarray"], sampling_rate: int = 250) -> Dict[str, Any]:
    from ai.ecg.inference.pipeline import ECGInferenceService
    return ECGInferenceService.get_instance().analyze(signal_input, sampling_rate=sampling_rate)
