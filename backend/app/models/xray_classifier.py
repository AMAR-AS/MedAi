"""
Chest X-Ray Pathology Classifier (DenseNet-121 Canonical Architecture)
Re-exports the gold-standard TorchXRayVision DenseNet-121 model for chest radiograph classification.
"""

import torch
import torch.nn as nn
import torchxrayvision as xrv

class ChestXRayDenseNet(nn.Module):
    """
    Canonical DenseNet-121 architecture pretrained on multi-source chest radiograph corpora
    (NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest).
    """
    def __init__(self, weights: str = "densenet121-res224-all"):
        super().__init__()
        self.model = xrv.models.DenseNet(weights=weights)
        self.pathologies = self.model.pathologies

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

# Legacy alias for backwards compatibility
ChestXRayCNN = ChestXRayDenseNet
