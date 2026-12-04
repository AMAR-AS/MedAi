"""
Chest X-Ray Configuration & Pathologies Definition
"""

from typing import List

# Complete NIH / CheXpert / PadChest / MIMIC pathology vocabulary supported by DenseNet121-all
PATHOLOGIES: List[str] = [
    'Atelectasis',
    'Consolidation',
    'Infiltration',
    'Pneumothorax',
    'Edema',
    'Emphysema',
    'Fibrosis',
    'Effusion',
    'Pneumonia',
    'Pleural_Thickening',
    'Cardiomegaly',
    'Nodule',
    'Mass',
    'Hernia',
    'Lung Lesion',
    'Fracture',
    'Lung Opacity',
    'Enlarged Cardiomediastinum'
]

# Core findings displayed prominently in clinical dashboard
PRIMARY_DIAGNOSTIC_CLASSES: List[str] = [
    "Pneumonia",
    "Cardiomegaly",
    "Infiltration",
    "Atelectasis",
    "Effusion",
    "Consolidation",
    "Pneumothorax",
    "Normal"
]

INPUT_SIZE = (224, 224)
MODEL_NAME = "DenseNet121-res224-all"
MODEL_VERSION = "1.5.7-xrv"
DATASET_SOURCE = "NIH ChestX-ray14 + CheXpert + PadChest + MIMIC-CXR"

# Severity thresholds based on clinical probability
SEVERITY_THRESHOLDS = {
    "Severe": 0.75,
    "Moderate": 0.45,
    "Mild": 0.25,
    "Normal/Low": 0.0
}

