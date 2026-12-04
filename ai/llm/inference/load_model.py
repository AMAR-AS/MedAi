"""
Model Loader & Lifecycle Manager for MedReport AI.
Manages base model loading, 4-bit NF4 quantized weights, and PEFT LoRA adapter injection.
Implements a process-level Singleton to prevent reloading models on every API request.
"""

import os
import gc
from pathlib import Path
from typing import Optional, Tuple, Any

from ai.llm.training.trainer_utils import load_yaml_config, get_compute_dtype, create_bnb_config

class MedReportLLMManager:
    """
    Singleton Manager for Qwen3-4B base model and MedReport PEFT LoRA adapter.
    """
    _instance = None
    _model = None
    _tokenizer = None
    _adapter_path = None
    _is_adapter_loaded = False
    _base_model_id = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.config_dir = self.base_dir / "configs"
        self.model_cfg = load_yaml_config(self.config_dir / "model_config.yaml")
        self.inference_cfg = load_yaml_config(self.config_dir / "inference_config.yaml")
        self._base_model_id = self.model_cfg["model"]["model_id"]

    def load(self, adapter_path: Optional[str] = None, force_cpu: bool = False):
        """
        Loads base model and attaches fine-tuned adapter if available.
        """
        if self._model is not None and (adapter_path == self._adapter_path or adapter_path is None):
            return self._model, self._tokenizer

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel
        except ImportError as e:
            raise RuntimeError(f"Hugging Face transformers/peft not available in environment: {e}")

        device_available = torch.cuda.is_available() and not force_cpu
        compute_dtype = get_compute_dtype() if device_available else torch.float32

        print(f"[MedReport LLM] Loading Tokenizer: {self._base_model_id}...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._base_model_id,
            trust_remote_code=True,
            padding_side="right",
            use_fast=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto" if device_available else "cpu",
            "torch_dtype": compute_dtype
        }

        if device_available and self.inference_cfg["runtime"].get("load_in_4bit", True):
            load_kwargs["quantization_config"] = create_bnb_config(compute_dtype)

        print(f"[MedReport LLM] Loading Base Model: {self._base_model_id} (Hardware: {'CUDA' if device_available else 'CPU'})...")
        base_model = AutoModelForCausalLM.from_pretrained(
            self._base_model_id,
            **load_kwargs
        )

        # Attach LoRA adapter if path provided and exists
        target_adapter = adapter_path or str(self.base_dir / "artifacts" / "checkpoints" / "medreport-qwen3-4b" / "final_adapter")
        if target_adapter and os.path.exists(target_adapter):
            print(f"[MedReport LLM] Injecting fine-tuned PEFT adapter from {target_adapter}...")
            self._model = PeftModel.from_pretrained(base_model, target_adapter)
            self._adapter_path = target_adapter
            self._is_adapter_loaded = True
        else:
            print("[MedReport LLM] No fine-tuned adapter found at target path. Running with base model.")
            self._model = base_model
            self._is_adapter_loaded = False

        self._model.eval()
        return self._model, self._tokenizer

    def unload(self):
        """
        Releases GPU memory and destroys active model instance.
        """
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
        self._is_adapter_loaded = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def has_adapter(self) -> bool:
        return self._is_adapter_loaded

    @property
    def metadata(self) -> dict:
        return {
            "base_model": self._base_model_id,
            "is_loaded": self.is_loaded,
            "has_fine_tuned_adapter": self.has_adapter,
            "adapter_path": self._adapter_path
        }

