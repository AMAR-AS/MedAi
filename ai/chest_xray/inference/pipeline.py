"""
Chest X-Ray Deep Learning Inference Service
Powered by Pretrained DenseNet-121 (NIH ChestX-ray14 / CheXpert / MIMIC)
"""

import io
import base64
import numpy as np
from PIL import Image
import torch
import torchxrayvision as xrv

from ai.chest_xray.configs.config import (
    PATHOLOGIES,
    PRIMARY_DIAGNOSTIC_CLASSES,
    MODEL_NAME,
    MODEL_VERSION,
    DATASET_SOURCE,
    SEVERITY_THRESHOLDS
)
from ai.chest_xray.preprocessing.transforms import load_and_preprocess_cxr
from ai.chest_xray.inference.gradcam import DenseNetGradCAM, generate_jet_colormap

class ChestXRayInferenceService:
    """
    Reusable, CPU-optimized Chest Radiography Analysis Engine.
    """
    _instance = None
    _model = None
    _gradcam = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        print(f"[CXR Engine] Initializing {MODEL_NAME} with weights from {DATASET_SOURCE}...")
        self.model = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.model.eval()
        self.gradcam = DenseNetGradCAM(self.model)
        self.pathologies = self.model.pathologies

    def analyze(self, image_bytes: bytes) -> dict:
        """
        Executes genuine deep learning inference on chest radiograph bytes.
        Returns full multi-label findings, top finding, Grad-CAM heatmap, and quality metadata.
        """
        try:
            tensor, raw_pil, quality_metrics = load_and_preprocess_cxr(image_bytes)
        except Exception as e:
            return {
                "findings": [{"label": "Unreadable Image", "probability": 0.0, "severity": "None"}],
                "top_finding": {"label": "Unreadable Image", "probability": 0.0, "severity": "None"},
                "heatmap_base64": "",
                "original_base64": "",
                "quality_adequate": False,
                "uncertainty_flag": True,
                "error": f"Failed to decode radiograph: {str(e)}",
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION
            }

        # Model Inference
        # In torchxrayvision, logits are unnormalized log-odds
        logits = self.model(tensor)
        probabilities = torch.sigmoid(logits)[0].detach().cpu().numpy()

        prob_dict = {name: float(probabilities[i]) for i, name in enumerate(self.pathologies)}

        # Build structured findings list
        findings = []
        for name, prob in prob_dict.items():
            if prob >= SEVERITY_THRESHOLDS["Severe"]:
                severity = "Severe"
            elif prob >= SEVERITY_THRESHOLDS["Moderate"]:
                severity = "Moderate"
            elif prob >= SEVERITY_THRESHOLDS["Mild"]:
                severity = "Mild"
            else:
                severity = "Normal/Low"

            findings.append({
                "label": name,
                "probability": round(float(prob), 4),
                "severity": severity
            })

        # Sort findings by probability descending
        findings.sort(key=lambda x: x["probability"], reverse=True)

        # Determine primary / top finding
        highest_pathology = findings[0]
        if highest_pathology["probability"] < 0.35:
            # Below clinical threshold -> Classified as Normal / Clear lung fields
            normal_prob = round(1.0 - float(highest_pathology["probability"]), 3)
            top_finding = {
                "label": "Normal",
                "probability": normal_prob,
                "severity": "Within Normal Limits"
            }
            # Put Normal at the top of display list if normal
            findings.insert(0, {
                "label": "Normal",
                "probability": normal_prob,
                "severity": "Within Normal Limits"
            })
        else:
            top_finding = highest_pathology

        uncertainty_flag = quality_metrics.get("uncertainty_flag", False)
        if top_finding["probability"] < 0.50 and top_finding["label"] != "Normal":
            uncertainty_flag = True

        # Target class index for Grad-CAM
        target_pathology = top_finding["label"]
        if target_pathology == "Normal" or target_pathology not in self.pathologies:
            target_class_idx = self.pathologies.index("Pneumonia") if "Pneumonia" in self.pathologies else 0
        else:
            target_class_idx = self.pathologies.index(target_pathology)

        # Compute Genuine Grad-CAM
        cam_norm = self.gradcam.compute(tensor, target_class_idx)

        # Convert original image to 224x224 RGB
        orig_resized = raw_pil.convert("RGB").resize((224, 224), resample=Image.Resampling.BILINEAR)
        orig_arr = np.array(orig_resized)

        # Generate JET heatmap overlay
        jet_heatmap = generate_jet_colormap(cam_norm)

        # Alpha-blend Grad-CAM over original radiograph (50/50 blend)
        blended = (0.50 * orig_arr + 0.50 * jet_heatmap).astype(np.uint8)

        # Base64 encodings
        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        heatmap_base64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        orig_buf = io.BytesIO()
        orig_resized.save(orig_buf, format="PNG")
        orig_base64 = "data:image/png;base64," + base64.b64encode(orig_buf.getvalue()).decode("utf-8")

        # Opacity coverage estimation
        opacity_coverage_pct = round(float(np.mean(cam_norm > 0.45) * 100), 1)

        return {
            "findings": findings[:10],  # Top 10 clinical findings
            "all_pathology_probabilities": prob_dict,
            "top_finding": top_finding,
            "quality_adequate": quality_metrics["quality_adequate"],
            "uncertainty_flag": uncertainty_flag,
            "quality_warning": quality_metrics.get("warning") or quality_metrics.get("warning_message") or "",
            "heatmap_base64": heatmap_base64,
            "original_base64": orig_base64,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "dataset_source": DATASET_SOURCE,
            "metrics": {
                "image_dimensions": quality_metrics["original_dimensions"],
                "std_deviation": quality_metrics["std_dev"],
                "mean_intensity": quality_metrics["mean_intensity"],
                "gradcam_target_class": self.pathologies[target_class_idx],
                "estimated_opacity_coverage_pct": opacity_coverage_pct,
                "is_dicom": quality_metrics["is_dicom"]
            }
        }
