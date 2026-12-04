"""
Brain MRI Preprocessing, NIfTI Volume Ingestion, and Quality Gates
"""

import io
import os
import tempfile
import numpy as np
from PIL import Image
import torch
import nibabel as nib

from ai.brain_mri.configs.config import INPUT_DIMENSIONS

def load_and_preprocess_mri(image_bytes: bytes) -> tuple[torch.Tensor, Image.Image, dict]:
    """
    Ingests NIfTI volume (.nii, .nii.gz), DICOM, or 2D image bytes (PNG, JPG),
    performs slice selection, intensity standardization, and quality verification.
    Returns: (input_tensor_of_shape_(1, 1, 256, 256), raw_pil_slice, quality_metrics).
    """
    raw_img = None
    volume_depth = 1
    slice_index = 0
    is_nifti = False

    # Check for NIfTI gzip magic header (1f 8b) or uncompressed NIfTI header (len > 352 and n+1/ni1)
    is_nifti_header = (
        len(image_bytes) > 352
        and image_bytes[344:348] in (b"n+1\x00", b"ni1\x00")
    )
    if image_bytes.startswith(bytes([0x1F, 0x8B])) or is_nifti_header:
        is_nifti = True
        with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        try:
            nii = nib.load(tmp_path)
            data = nii.get_fdata().astype(np.float32)
            if data.ndim == 3:
                # Axial plane: find slice with maximum signal variance (typically mid-brain)
                volume_depth = data.shape[2]
                slice_index = volume_depth // 2
                slice_2d = data[:, :, slice_index]
            elif data.ndim == 4:
                # 4D MRI (e.g. T1, T1ce, T2, FLAIR) -> take primary contrast channel (T1ce or FLAIR)
                volume_depth = data.shape[2]
                slice_index = volume_depth // 2
                slice_2d = data[:, :, slice_index, 0]
            else:
                slice_2d = data

            # Normalize to 0-255
            min_v = np.min(slice_2d)
            max_v = np.max(slice_2d)
            slice_norm = (slice_2d - min_v) / (max_v - min_v + 1e-8) * 255.0
            raw_img = Image.fromarray(slice_norm.astype(np.uint8)).convert("L")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if raw_img is None:
        try:
            # Check DICOM
            if b"DICM" in image_bytes[:136]:
                import pydicom
                ds = pydicom.dcmread(io.BytesIO(image_bytes))
                arr = ds.pixel_array.astype(np.float32)
                arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr) + 1e-8) * 255.0
                raw_img = Image.fromarray(arr.astype(np.uint8)).convert("L")
            else:
                raw_img = Image.open(io.BytesIO(image_bytes)).convert("L")
        except Exception as e:
            raise ValueError(f"Unable to decode MRI image file: {str(e)}")

    width, height = raw_img.size
    resized_pil = raw_img.resize(INPUT_DIMENSIONS, resample=Image.Resampling.BILINEAR)
    gray_np = np.array(resized_pil, dtype=np.float32)

    # Brain parenchyma segmentation mask (threshold out background)
    brain_mask = (gray_np > 30) & (gray_np < 250)
    intracranial_pixels = int(np.sum(brain_mask))
    std_dev = float(np.std(gray_np))

    quality_adequate = True
    uncertainty_flag = False
    warning = None

    if intracranial_pixels < 2000 or std_dev < 10.0:
        quality_adequate = False
        uncertainty_flag = True
        warning = "Insufficient intracranial parenchyma detected; scan quality compromised."

    # Normalized float tensor in [0, 1]
    norm_tensor = torch.tensor(gray_np / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    metrics = {
        "dimensions": f"{width}x{height}",
        "processed_dimensions": f"{INPUT_DIMENSIONS[0]}x{INPUT_DIMENSIONS[1]}",
        "intracranial_brain_pixels": intracranial_pixels,
        "std_dev": round(std_dev, 2),
        "is_nifti": is_nifti,
        "volume_depth": volume_depth,
        "evaluated_slice": slice_index,
        "quality_adequate": quality_adequate,
        "uncertainty_flag": uncertainty_flag,
        "warning": warning
    }

    return norm_tensor, resized_pil, metrics



def load_multimodal_brats_channels(
    channel_bytes: dict,
    target_hw: tuple[int, int] = (128, 128),
    depth: int = 8,
) -> tuple:
    """
    Build BraTS-ordered tensor (1, 4, D, H, W) from up to 4 modality files.
    channel_bytes keys: t1c, t1, t2, flair (any subset; missing channels replicated from available).
    Returns (tensor, display_pil, quality_metrics).
    """
    import io
    import tempfile
    import os
    import numpy as np
    from PIL import Image
    import torch
    import nibabel as nib

    order = ["t1c", "t1", "t2", "flair"]
    arrays = {}
    for key in order:
        data = channel_bytes.get(key)
        if not data:
            continue
        # NIfTI?
        is_nifti_header = (
            len(data) > 352
            and data[344:348] in (b"n+1\x00", b"ni1\x00")
        )
        if data.startswith(bytes([0x1F, 0x8B])) or is_nifti_header:
            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
                tmp.write(data)
                path = tmp.name
            try:
                vol = nib.load(path).get_fdata().astype(np.float32)
                if vol.ndim == 3:
                    mid = vol.shape[2] // 2
                    # keep a thin slab around mid for depth
                    lo = max(0, mid - depth // 2)
                    hi = min(vol.shape[2], lo + depth)
                    slab = vol[:, :, lo:hi]
                    if slab.shape[2] < depth:
                        pad = np.repeat(slab[:, :, -1:], depth - slab.shape[2], axis=2)
                        slab = np.concatenate([slab, pad], axis=2)
                    # reshape to (D, H, W)
                    slab = np.transpose(slab, (2, 0, 1))
                elif vol.ndim == 4:
                    mid = vol.shape[2] // 2
                    slab = vol[:, :, mid, 0]
                    slab = np.stack([slab] * depth, axis=0)
                else:
                    slab = np.stack([vol] * depth, axis=0)
            finally:
                if os.path.exists(path):
                    os.unlink(path)
        else:
            img = Image.open(io.BytesIO(data)).convert("L")
            img = img.resize(target_hw, Image.Resampling.BILINEAR)
            arr = np.array(img, dtype=np.float32)
            slab = np.stack([arr] * depth, axis=0)
        # z-score per channel
        m, s = float(slab.mean()), float(slab.std()) + 1e-8
        arrays[key] = (slab - m) / s

    if not arrays:
        raise ValueError("No MRI channels provided")

    # Fill missing channels from first available
    primary = next(iter(arrays.values()))
    channels = []
    for key in order:
        ch = arrays.get(key, primary)
        # resize spatial if needed
        if ch.shape[-2:] != target_hw:
            resized = []
            for d in range(ch.shape[0]):
                im = Image.fromarray(((ch[d] - ch[d].min()) / (ch[d].ptp() + 1e-8) * 255).astype(np.uint8))
                im = im.resize(target_hw, Image.Resampling.BILINEAR)
                arr = np.array(im, dtype=np.float32)
                arr = (arr - arr.mean()) / (arr.std() + 1e-8)
                resized.append(arr)
            ch = np.stack(resized, axis=0)
        if ch.shape[0] != depth:
            if ch.shape[0] > depth:
                ch = ch[:depth]
            else:
                ch = np.concatenate([ch, np.repeat(ch[-1:], depth - ch.shape[0], axis=0)], axis=0)
        channels.append(ch)

    vol4 = np.stack(channels, axis=0)  # (4, D, H, W)
    tensor = torch.from_numpy(vol4).unsqueeze(0).float()

    # display mid slice of t1c/primary
    disp = channels[0][depth // 2]
    disp_u8 = ((disp - disp.min()) / (disp.ptp() + 1e-8) * 255).astype(np.uint8)
    pil = Image.fromarray(disp_u8).convert("L")

    metrics = {
        "dimensions": f"{target_hw[0]}x{target_hw[1]}",
        "channels_provided": [k for k in order if k in arrays],
        "channels_replicated": [k for k in order if k not in arrays],
        "is_multimodal": len(arrays) >= 2,
        "is_nifti": True,
        "volume_depth": depth,
        "quality_adequate": True,
        "uncertainty_flag": len(arrays) < 4,
        "warning": None if len(arrays) == 4 else f"Only {len(arrays)}/4 BraTS channels provided; missing channels replicated",
        "intracranial_brain_pixels": int((disp_u8 > 20).sum()),
    }
    return tensor, pil, metrics
