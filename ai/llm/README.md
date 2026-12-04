# MedReport AI — LLM Fine-Tuning & Inference Subsystem

This workspace contains the complete Hugging Face QLoRA fine-tuning, evaluation, and inference pipeline for **MedReport AI**, fine-tuning `Qwen/Qwen3-4B` to produce structured preliminary clinical reports from multimodal deep learning outputs.

---

## Directory Architecture

```text
ai/llm/
├── configs/
│   ├── model_config.yaml         # Qwen3-4B parameters & 4-bit NF4 configuration
│   ├── training_config.yaml      # Colab Free hyperparameters (batch size 1, seq len 512, paged AdamW)
│   ├── lora_config.yaml          # Rank 8, Alpha 16 LoRA adapter parameters
│   └── inference_config.yaml     # Deterministic generation settings & token limits
│
├── datasets/
│   ├── raw/                      # Ingested raw modality findings
│   ├── processed/                # Formatted ChatML conversation pairs (*_chatml.jsonl)
│   ├── train.jsonl               # Validated synthetic training examples (CXR, MRI, ECG, Lab, Multimodal)
│   ├── validation.jsonl          # Held-out validation split
│   ├── test.jsonl                # Independent test split with adversarial negative controls
│   └── dataset_card.md           # Schema specification, licensing, and synthetic data disclaimer
│
├── notebooks/
│   └── medreport_qlora_training.ipynb  # Self-contained Google Colab GPU training notebook
│
├── scripts/
│   ├── check_environment.py      # Hardware diagnostic & GPU memory inspector
│   ├── validate_dataset.py       # JSON schema & cross-split leakage validator
│   ├── prepare_dataset.py        # ChatML conversation formatter
│   ├── estimate_resources.py     # Colab Free VRAM footprint estimator
│   └── evaluate_model.py         # Comparative benchmark runner (Base vs Fine-Tuned)
│
├── training/
│   ├── train_lora.py             # QLoRA fine-tuning engine with dry-run & resume support
│   └── trainer_utils.py          # Quantization, PEFT config, and memory cleanup utilities
│
├── inference/
│   ├── load_model.py             # Singleton base model & LoRA adapter manager
│   └── generate_report.py        # Structured report generation and JSON output parser
│
├── evaluation/
│   ├── evaluate_base.py          # Zero-shot baseline benchmark runner
│   ├── evaluate_finetuned.py     # Fine-tuned adapter benchmark runner
│   ├── evaluation_metrics.py     # Clinical QA metrics (grounding, hallucination rate, completeness)
│   └── test_cases.jsonl          # 10 clinical scenario and negative control test cases
│
├── COLAB_SETUP.md                # Step-by-step Colab GPU execution & Drive sync guide
├── LLM_TRAINING_GUIDE.md         # QLoRA methodology & hyperparameter rationale
├── DATASET_PREPARATION.md        # Dataset schema & synthetic data policy
├── MODEL_EVALUATION.md           # Evaluation metrics & clinical safety benchmarks
├── LLM_INTEGRATION.md            # FastAPI backend & React frontend integration guide
├── requirements.txt              # Dedicated Python dependencies
└── README.md                     # This file
```

---

## Quick Start (Local Antigravity Verification)

1. **Verify Environment:**
   ```powershell
   python ai/llm/scripts/check_environment.py
   ```
2. **Validate Synthetic Datasets:**
   ```powershell
   python ai/llm/scripts/validate_dataset.py
   ```
3. **Build ChatML Formatted Splits:**
   ```powershell
   python ai/llm/scripts/prepare_dataset.py
   ```
4. **Estimate Colab GPU Memory Footprint:**
   ```powershell
   python ai/llm/scripts/estimate_resources.py
   ```

---

## Cloud GPU Training

Follow [COLAB_SETUP.md](COLAB_SETUP.md) to open `ai/llm/notebooks/medreport_qlora_training.ipynb` in Google Colab, select an NVIDIA T4 GPU, and execute fine-tuning with automatic Google Drive persistence.

