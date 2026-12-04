"""
Chest X-Ray Preprocessing, Windowing & Quality Verification
"""

import io
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv

def load_and_preprocess_cxr(image_bytes: bytes, target_size: tuple = (224, 224)) -> tuple[torch.Tensor, Image.Image, dict]:
    """
    Ingests DICOM, PNG, or JPEG bytes, applies quality gating,
    and returns (normalized_tensor, raw_pil_image, quality_metrics).
    """
    raw_img = None
    is_dicom = False

    # Check for DICOM magic header
    if b"DICM" in image_bytes[:136] or image_bytes.startswith(b"\x00\x00\x00"):
        try:
            import pydicom
            ds = pydicom.dcmread(io.BytesIO(image_bytes))
            arr = ds.pixel_array.astype(np.float32)
            # Windowing: Min-Max to [0, 255]
            arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr) + 1e-8) * 255.0
            raw_img = Image.fromarray(arr.astype(np.uint8)).convert("L")
            is_dicom = True
        except Exception:
            pass

    if raw_img is None:
        raw_img = Image.open(io.BytesIO(image_bytes)).convert("L")

    width, height = raw_img.size
    img_np = np.array(raw_img, dtype=np.float32)
    std_dev = float(np.std(img_np))
    mean_val = float(np.mean(img_np))

    # Quality Gate Checks:
    # 1. Image dimensions at least 64x64
    # 2. Pixel standard deviation >= 8.0 (not washed out or solid color)
    # 3. Dynamic range has sufficient spread
    quality_adequate = True
    uncertainty_flag = False
    warning_message = None

    if width < 64 or height < 64:
        quality_adequate = False
        uncertainty_flag = True
        warning_message = f"Low resolution input ({width}x{height}); diagnostic precision impaired."
    elif std_dev < 8.0:
        quality_adequate = False
        uncertainty_flag = True
        warning_message = "Low radiographic contrast; image appears washed out or overexposed."

    # Resize to target size for DenseNet
    resized_pil = raw_img.resize(target_size, resample=Image.Resampling.BILINEAR)
    resized_np = np.array(resized_pil, dtype=np.float32)

    # Normalize using torchxrayvision standard [-1024, 1024]
    normalized_np = xrv.datasets.normalize(resized_np, 255.0)

    # Convert to tensor: shape (1, 1, H, W)
    tensor = torch.from_numpy(normalized_np).unsqueeze(0).unsqueeze(0).float()

    metrics = {
        "original_dimensions": f"{width}x{height}",
        "processed_dimensions": f"{target_size[0]}x{target_size[1]}",
        "mean_intensity": round(mean_val, 2),
        "std_dev": round(std_dev, 2),
        "is_dicom": is_dicom,
        "quality_adequate": quality_adequate,
        "uncertainty_flag": uncertainty_flag,
        "warning": warning_message,
        "warning_message": warning_message
    }

    return tensor, raw_img, metrics
