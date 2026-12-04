
"""
Brain MRI Tumor Segmentation — BraTS-trained MONAI SegResNet

Uses the official MONAI bundle `brats_mri_segmentation` (BraTS 2018):
  - Architecture: SegResNet
  - Input: 4-channel MRI (T1c, T1, T2, FLAIR)
  - Output: 3 tumor regions (Tumor Core, Whole Tumor, Enhancing Tumor)
  - Reported val mean Dice: ~0.85

For single-slice PNG/JPG inputs, the slice is expanded to a thin 4-channel
pseudo-volume so the pretrained 3D weights can run. Full multi-modal NIfTI
volumes use native 4-channel inference.

Research / decision-support only — not a cleared diagnostic device.
"""

from __future__ import annotations

import io
import base64
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

from ai.brain_mri.configs.config import (
    INPUT_DIMENSIONS,
    PIXEL_AREA_CM2,
    VOLUME_DEPTH_FACTOR,
)

logger = logging.getLogger("medreport.mri")

MODEL_NAME = "MONAI-SegResNet-BraTS2018"
MODEL_VERSION = "0.4.8-bundle"
DATASET_SOURCE = "BraTS 2018 (MONAI official bundle)"
BUNDLE_DIR = Path("storage/checkpoints/brats_bundle/brats_mri_segmentation")
CKPT_PATH = BUNDLE_DIR / "models" / "model.pt"

# BraTS output channels from the bundle
BRATS_CHANNELS = ["Tumor Core (TC)", "Whole Tumor (WT)", "Enhancing Tumor (ET)"]
# Map dominant region to simplified type for the rest of the app
TYPE_FROM_REGION = {
    "Enhancing Tumor (ET)": "Glioma",
    "Tumor Core (TC)": "Glioma",
    "Whole Tumor (WT)": "Glioma",
}


def _build_segresnet() -> torch.nn.Module:
    from monai.networks.nets import SegResNet
    net = SegResNet(
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
        init_filters=16,
        in_channels=4,
        out_channels=3,
        dropout_prob=0.2,
    )
    return net


def _load_brats_model(device: str = "cpu") -> Tuple[torch.nn.Module, bool]:
    """Load official BraTS SegResNet weights. Returns (model, loaded_ok)."""
    model = _build_segresnet()
    if not CKPT_PATH.exists():
        logger.warning("BraTS checkpoint missing at %s — model untrained", CKPT_PATH)
        model.eval()
        return model, False

    try:
        ckpt = torch.load(str(CKPT_PATH), map_location=device, weights_only=False)
        # Bundle checkpoints are often plain state_dict or under "state_dict" / "model"
        if isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                state = ckpt["state_dict"]
            elif "model" in ckpt:
                state = ckpt["model"]
            else:
                state = ckpt
        else:
            state = ckpt
        # Strip possible prefixes
        cleaned = {}
        for k, v in state.items():
            nk = k
            for prefix in ("module.", "network.", "model."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix):]
            cleaned[nk] = v
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing:
            logger.warning("BraTS load missing keys (first 5): %s", list(missing)[:5])
        model.eval()
        logger.info("Loaded official BraTS SegResNet from %s", CKPT_PATH)
        return model, True
    except Exception as e:
        logger.error("Failed to load BraTS weights: %s", e)
        model.eval()
        return model, False


def _preprocess_2d_to_brats_volume(gray: np.ndarray, depth: int = 8) -> torch.Tensor:
    """
    Convert a single axial slice (H,W) into BraTS-shaped tensor (1, 4, D, H, W).
    Replicates the slice across depth and all 4 modality channels (T1c/T1/T2/FLAIR).
    Intensity is z-scored per channel convention.
    """
    h, w = gray.shape
    # Resize to multiple of 8 for SegResNet
    target = 128
    pil = Image.fromarray(gray.astype(np.uint8)).resize((target, target), Image.Resampling.BILINEAR)
    arr = np.array(pil, dtype=np.float32)
    # Z-score
    m, s = arr.mean(), arr.std() + 1e-8
    arr = (arr - m) / s
    # Stack depth
    vol = np.stack([arr] * depth, axis=0)  # (D, H, W)
    # 4 modalities (replicate single contrast)
    vol4 = np.stack([vol, vol, vol, vol], axis=0)  # (4, D, H, W)
    tensor = torch.from_numpy(vol4).unsqueeze(0).float()  # (1, 4, D, H, W)
    return tensor


def _postprocess_brats_output(
    logits: torch.Tensor,
    original_size: Tuple[int, int],
) -> Tuple[np.ndarray, dict]:
    """
    logits: (1, 3, D, H, W) — TC, WT, ET
    Returns binary lesion mask at original_size and region stats.
    """
    probs = torch.sigmoid(logits)[0].cpu().numpy()  # (3, D, H, W)
    # Take center depth slice
    d = probs.shape[1]
    mid = d // 2
    tc, wt, et = probs[0, mid], probs[1, mid], probs[2, mid]

    # Whole tumor is the primary detection mask
    wt_mask = wt > 0.45
    et_mask = et > 0.45
    tc_mask = tc > 0.45
    lesion = wt_mask | et_mask | tc_mask

    # Resize mask back to original processed size (256x256 typically)
    mask_img = Image.fromarray((lesion.astype(np.uint8) * 255))
    mask_img = mask_img.resize(original_size, Image.Resampling.NEAREST)
    lesion_2d = np.array(mask_img) > 128

    # Mild clean-up
    mask_img = Image.fromarray((lesion_2d.astype(np.uint8) * 255))
    mask_img = mask_img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    lesion_2d = np.array(mask_img) > 128

    region_scores = {
        "Tumor Core (TC)": float(tc.mean()),
        "Whole Tumor (WT)": float(wt.mean()),
        "Enhancing Tumor (ET)": float(et.mean()),
        "tc_max": float(tc.max()),
        "wt_max": float(wt.max()),
        "et_max": float(et.max()),
    }
    return lesion_2d, region_scores


class BrainMRIInferenceService:
    """BraTS-trained MONAI SegResNet brain tumor segmentation service."""

    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = "cpu"
        print(f"[MRI Engine] Loading official {MODEL_NAME} ({DATASET_SOURCE})...")
        self.model, self.brats_weights_loaded = _load_brats_model(self.device)
        self.model.to(self.device)
        status = "BraTS pretrained weights LOADED" if self.brats_weights_loaded else "WARNING: weights NOT loaded"
        print(f"[MRI Engine] {status}")

    def analyze(self, image_bytes: bytes = None, channels: dict | None = None) -> dict:
        from ai.brain_mri.preprocessing.transforms import load_and_preprocess_mri, load_multimodal_brats_channels

        use_multimodal = bool(channels and any(channels.get(k) for k in ("t1c", "t1", "t2", "flair")))
        try:
            if use_multimodal:
                vol, raw_pil, quality_metrics = load_multimodal_brats_channels(channels, target_hw=(128, 128), depth=8)
            else:
                if not image_bytes:
                    raise ValueError("Provide image_bytes or channels={t1c,t1,t2,flair}")
                _, raw_pil, quality_metrics = load_and_preprocess_mri(image_bytes)
                vol = None
        except Exception as e:
            return {
                "tumor_detected": False,
                "tumor_type": None,
                "tumor_confidence": 0.0,
                "tumor_area_cm2": 0.0,
                "estimated_volume_cm3": 0.0,
                "mask_base64": "",
                "original_base64": "",
                "quality_adequate": False,
                "uncertainty_flag": True,
                "error": f"Failed to process MRI scan: {str(e)}",
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "inference_mode": "error",
                "brats_weights_loaded": self.brats_weights_loaded,
            }

        gray_np = np.array(raw_pil, dtype=np.float32)
        h, w = gray_np.shape

        # Build BraTS 4-channel volume and run SegResNet
        lesion = np.zeros((h, w), dtype=bool)
        region_scores = {}
        inference_mode = "brats_segresnet"
        try:
            if vol is None:
                vol = _preprocess_2d_to_brats_volume(gray_np, depth=8)
            vol = vol.to(self.device)
            with torch.no_grad():
                # Sliding-window not required for small thin volume; direct forward
                # SegResNet expects spatial dims divisible by 8 — 240 is fine
                logits = self.model(vol)  # (1, 3, D, H, W)
            lesion, region_scores = _postprocess_brats_output(logits, (w, h))
        except Exception as e:
            logger.exception("BraTS inference failed: %s", e)
            inference_mode = "brats_failed_fallback"
            # Minimal intensity fallback so API still returns something
            thr = max(float(np.percentile(gray_np[gray_np > 20], 90)) if (gray_np > 20).any() else 200, 180)
            yy, xx = np.ogrid[:h, :w]
            intracranial = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) < (min(h, w) * 0.4) ** 2
            lesion = intracranial & (gray_np >= thr)

        lesion_pixel_count = int(lesion.sum())
        tumor_detected = lesion_pixel_count >= 40

        if tumor_detected:
            tumor_area_cm2 = round(lesion_pixel_count * PIXEL_AREA_CM2, 2)
            estimated_volume_cm3 = round(tumor_area_cm2 * VOLUME_DEPTH_FACTOR, 2)

            # Dominant region → type + confidence
            et_max = region_scores.get("et_max", 0.0)
            wt_max = region_scores.get("wt_max", 0.0)
            tc_max = region_scores.get("tc_max", 0.0)
            conf = float(max(et_max, wt_max, tc_max, 0.5))
            conf = float(np.clip(conf, 0.5, 0.98))
            if et_max >= wt_max and et_max >= tc_max:
                dominant = "Enhancing Tumor (ET)"
            elif tc_max >= wt_max:
                dominant = "Tumor Core (TC)"
            else:
                dominant = "Whole Tumor (WT)"
            tumor_type = TYPE_FROM_REGION.get(dominant, "Glioma")

            orig_rgb = np.array(raw_pil.convert("RGB"))
            overlay = orig_rgb.copy()
            edge_img = Image.fromarray((lesion.astype(np.uint8) * 255)).filter(ImageFilter.FIND_EDGES)
            edge_arr = np.array(edge_img) > 100
            overlay[lesion, 0] = np.clip(overlay[lesion, 0] * 0.55 + 235 * 0.45, 0, 255)
            overlay[lesion, 1] = np.clip(overlay[lesion, 1] * 0.55 + 45 * 0.45, 0, 255)
            overlay[lesion, 2] = np.clip(overlay[lesion, 2] * 0.55 + 65 * 0.45, 0, 255)
            overlay[edge_arr, 0] = 0
            overlay[edge_arr, 1] = 255
            overlay[edge_arr, 2] = 255
        else:
            tumor_type = None
            conf = 0.0
            tumor_area_cm2 = 0.0
            estimated_volume_cm3 = 0.0
            overlay = np.array(raw_pil.convert("RGB"))

        buf = io.BytesIO()
        Image.fromarray(overlay.astype(np.uint8)).save(buf, format="PNG")
        mask_base64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
        orig_buf = io.BytesIO()
        raw_pil.save(orig_buf, format="PNG")
        orig_base64 = "data:image/png;base64," + base64.b64encode(orig_buf.getvalue()).decode("utf-8")

        uncertainty_flag = (
            quality_metrics.get("uncertainty_flag", False)
            or not self.brats_weights_loaded
            or (tumor_detected and conf < 0.55)
            or inference_mode != "brats_segresnet"
        )

        return {
            "tumor_detected": tumor_detected,
            "tumor_type": tumor_type,
            "tumor_confidence": round(float(conf), 3) if tumor_detected else 0.0,
            "tumor_area_cm2": tumor_area_cm2,
            "estimated_volume_cm3": estimated_volume_cm3,
            "quality_adequate": quality_metrics.get("quality_adequate", True),
            "uncertainty_flag": uncertainty_flag,
            "mask_base64": mask_base64,
            "original_base64": orig_base64,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "dataset_source": DATASET_SOURCE,
            "inference_mode": inference_mode,
            "input_mode": ("multimodal_brats" if channels and any(channels.get(k) for k in ("t1c","t1","t2","flair")) else "single_slice_or_volume"),
            "brats_weights_loaded": self.brats_weights_loaded,
            "brats_regions": region_scores,
            "metrics": {
                "slice_dimensions": quality_metrics.get("dimensions"),
                "slice_plane": "Axial",
                "contrast_enhanced": True,
                "intracranial_brain_pixels": quality_metrics.get("intracranial_brain_pixels"),
                "lesion_pixels": lesion_pixel_count,
                "is_nifti": quality_metrics.get("is_nifti"),
                "volume_depth": quality_metrics.get("volume_depth"),
                "brats_channels": BRATS_CHANNELS,
                "val_mean_dice_reported": 0.8518,
            },
            "disclaimer": (
                "Uses official MONAI BraTS 2018 SegResNet weights. "
                "Single-slice inputs are expanded to a 4-channel pseudo-volume "
                "(T1c/T1/T2/FLAIR replicated). Full multi-modal 3D NIfTI yields "
                "best results. Research use only — not for clinical diagnosis."
            ),
        }
