"""
Genuine Gradient-Weighted Class Activation Mapping (Grad-CAM) for DenseNet121
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

def generate_jet_colormap(cam_2d: np.ndarray) -> np.ndarray:
    """
    Produces standard diagnostic JET RGB heatmap from normalized [0, 1] matrix.
    """
    cam_2d = np.clip(cam_2d, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * cam_2d - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam_2d - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam_2d - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return rgb.astype(np.uint8)

class DenseNetGradCAM:
    """
    Computes genuine feature-attribution Grad-CAM heatmaps from the final convolutional
    dense block of DenseNet121.
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module = None):
        self.model = model
        # Target the final dense block before global pooling
        self.target_layer = target_layer or model.features.denseblock4
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def compute(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Computes 2D Grad-CAM heatmap for class_idx.
        Returns: normalized (224, 224) float32 array in [0, 1].
        """
        self.model.eval()
        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        
        # Forward pass
        logits = self.model(input_tensor)
        score = logits[0, class_idx]

        # Backward pass
        self.model.zero_grad()
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            return np.zeros((224, 224), dtype=np.float32)

        # Global average pooling on gradients
        gradients = self.gradients.detach()
        activations = self.activations.detach()
        pooled_gradients = torch.mean(gradients, dim=[2, 3], keepdim=True)

        # Weight activations by gradients
        cam = torch.sum(activations * pooled_gradients, dim=1).squeeze(0)
        cam = F.relu(cam).cpu().numpy()

        # Normalize to [0, 1]
        max_v = float(np.max(cam))
        min_v = float(np.min(cam))
        if max_v - min_v > 1e-8:
            cam = (cam - min_v) / (max_v - min_v)
        else:
            cam = np.zeros_like(cam)

        # Upsample to 224x224
        cam_pil = Image.fromarray((cam * 255.0).astype(np.uint8)).resize((224, 224), resample=Image.Resampling.BILINEAR)
        cam_upsampled = np.array(cam_pil, dtype=np.float32) / 255.0
        return cam_upsampled
