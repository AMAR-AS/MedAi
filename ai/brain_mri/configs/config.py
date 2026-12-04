"""
Brain MRI Oncology & Tumor Segmentation Configuration
BraTS 2018 — MONAI official SegResNet bundle
"""

from typing import List

TUMOR_TYPES: List[str] = [
    "Glioma",
    "Meningioma",
    "Pituitary",
]

INPUT_DIMENSIONS = (256, 256)
PIXEL_SPACING_CM = 0.08
PIXEL_AREA_CM2 = PIXEL_SPACING_CM * PIXEL_SPACING_CM
SLICE_THICKNESS_CM = 0.5
VOLUME_DEPTH_FACTOR = 1.85

MODEL_NAME = "MONAI-SegResNet-BraTS2018"
MODEL_VERSION = "0.4.8-bundle"
DATASET_SOURCE = "BraTS 2018 (MONAI official bundle)"

EVALUATION_METRICS = ["Dice", "Hausdorff95", "Sensitivity", "Specificity"]
