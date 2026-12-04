"""
Training Utilities & Helpers for MedReport AI QLoRA Fine-Tuning.
Handles model loading, 4-bit BitsAndBytes quantization, PEFT LoRA adapter setup,
Google Drive checkpoint management, and GPU memory safety.
"""

import os
import gc
import yaml
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

def load_yaml_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_compute_dtype(force_fp16: bool = False):
    """
    Selects optimal floating point precision based on CUDA hardware capability.
    Ampere (A100), Ada (L4), and Hopper natively accelerate bfloat16 (compute capability >= 8.0).
    T4 (Turing, compute capability 7.5) requires float16 for CUDA GEMM operations.
    """
    import torch
    if force_fp16:
        return torch.float16
    if torch.cuda.is_available():
        major_cc = torch.cuda.get_device_capability()[0]
        if major_cc >= 8:
            return torch.bfloat16
    return torch.float16

def create_bnb_config(compute_dtype):
    """
    Constructs BitsAndBytes 4-bit NormalFloat (NF4) quantization configuration.
    """
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype
    )

def create_lora_config(lora_cfg_dict: dict):
    """
    Builds PEFT LoraConfig targeting all linear projection layers.
    """
    from peft import LoraConfig, TaskType
    lora_params = lora_cfg_dict.get("lora", {})
    return LoraConfig(
        r=lora_params.get("r", 8),
        lora_alpha=lora_params.get("lora_alpha", 16),
        lora_dropout=lora_params.get("lora_dropout", 0.05),
        bias=lora_params.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_params.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ])
    )

def cleanup_gpu_memory():
    """
    Performs thorough GPU garbage collection and flushes CUDA cache.
    Crucial in Colab to avoid OOM across training, evaluation, and inference.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

def find_latest_checkpoint(checkpoint_dir: Path) -> Optional[str]:
    """
    Scans persistent Google Drive checkpoint directory to support resuming interrupted runs.
    """
    if not checkpoint_dir.exists():
        return None
    checkpoints = [
        d for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.startswith("checkpoint-")
    ]
    if not checkpoints:
        return None
    # Sort by step number
    checkpoints.sort(key=lambda x: int(x.name.split("-")[-1]))
    return str(checkpoints[-1])

