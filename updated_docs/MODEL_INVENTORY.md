# Model Inventory (v2.0 — Authoritative)

| Modality | Engine | Weights | Mode | Honest status |
|----------|--------|---------|------|---------------|
| Chest X-Ray | TorchXRayVision DenseNet-121 | `densenet121-res224-all` | Multi-label + Grad-CAM | **Genuine pretrained** |
| Brain MRI | MONAI SegResNet | Official bundle `brats_mri_segmentation` v0.4.8 (BraTS 2018) | 4-ch in → TC/WT/ET | **BraTS pretrained**; single PNG uses replicated modalities |
| ECG | 1D ResNet + Pan-Tompkins | `storage/checkpoints/ecg_1d_resnet_ptbxl.pt` | Rhythm classes | Checkpoint present; **validate before claims** |
| Laboratory | EasyOCR + rules | EasyOCR CRAFT/CRNN | Tests + flags | **Genuine OCR** |
| Report LLM | Template + RAG + QA agent | (optional LoRA not present) | Structured draft | **Template path is primary** |

## MRI details

- Checkpoint path: `storage/checkpoints/brats_bundle/brats_mri_segmentation/models/model.pt`
- Reported bundle val mean Dice ≈ **0.85** (MONAI metadata; not re-measured on demo PNGs)
- API fields: `inference_mode=brats_segresnet`, `brats_weights_loaded`, `brats_regions`
- Best input: multi-modal NIfTI (T1c, T1, T2, FLAIR). PNG demos are supported via pseudo-volume.

## Deprecated claims (do not use)

- “MRI mocked with seed 42 only” — **obsolete after BraTS bundle integration**
- “LLM LoRA active” — **false unless adapter files exist**
- Any FDA/CE diagnostic clearance — **false**
