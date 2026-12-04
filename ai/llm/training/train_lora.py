#!/usr/bin/env python3
"""
MedReport AI — QLoRA Fine-Tuning Engine for Qwen3-4B
Optimized for Google Colab Free (Hosted GPU, 4-bit NF4 Quantization, Rank 8 LoRA).
Includes dry-run validation, checkpoint recovery, and training safety gates.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

from ai.llm.training.trainer_utils import (
    load_yaml_config,
    get_compute_dtype,
    create_bnb_config,
    create_lora_config,
    cleanup_gpu_memory,
    find_latest_checkpoint
)

def parse_args():
    parser = argparse.ArgumentParser(description="MedReport AI QLoRA Training Engine")
    parser.add_argument("--dry-run", action="store_true", help="Execute forward-pass memory verification without updating weights")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU execution (for local syntax verification only)")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-device train batch size")
    parser.add_argument("--seq-len", type=int, default=None, help="Override maximum sequence length")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--resume", action="store_true", help="Explicitly resume from latest Google Drive checkpoint")
    parser.add_argument("--output-dir", type=str, default=None, help="Override checkpoint output directory")
    return parser.parse_args()

def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parent.parent
    config_dir = base_dir / "configs"
    dataset_dir = base_dir / "datasets" / "processed"

    # 1. Load Configurations
    model_cfg = load_yaml_config(config_dir / "model_config.yaml")
    training_cfg = load_yaml_config(config_dir / "training_config.yaml")
    lora_cfg = load_yaml_config(config_dir / "lora_config.yaml")

    print("=" * 65)
    print(" MedReport AI — QLoRA Fine-Tuning Execution Engine")
    print("=" * 65)

    import torch
    if not torch.cuda.is_available() and not args.force_cpu:
        print("[!] ERROR: CUDA is not available. Hosted GPU runtime is required for QLoRA training.")
        print("    If running on Google Colab, select: Runtime -> Change runtime type -> T4 GPU.")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"• Active Compute Hardware: {device_name} ({vram_gb} GB VRAM)")

    # 2. Extract Hyperparameters (Colab Free Optimized)
    model_id = model_cfg["model"]["model_id"]
    max_seq_length = args.seq_len or training_cfg["training"].get("max_seq_length", 512)
    per_device_batch_size = args.batch_size or training_cfg["training"].get("per_device_train_batch_size", 1)
    grad_accum = training_cfg["training"].get("gradient_accumulation_steps", 8)
    learning_rate = args.lr or training_cfg["training"].get("learning_rate", 2e-4)
    num_epochs = args.epochs or training_cfg["training"].get("num_train_epochs", 3)
    
    # Destination directory (Persistent Google Drive or local workspace)
    default_out = training_cfg["training"]["output_dir"]
    if not os.path.exists("/content/drive") and not args.output_dir:
        # Fallback to local workspace if not mounted in Colab Drive
        output_dir = Path(base_dir / "artifacts" / "checkpoints" / "medreport-qwen3-4b")
    else:
        output_dir = Path(args.output_dir or default_out)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"• Target Base Model:       {model_id}")
    print(f"• Quantization Scheme:     4-bit NF4 with Double Quantization")
    print(f"• Sequence Length:         {max_seq_length} tokens")
    print(f"• Batch Size / Grad Accum: {per_device_batch_size} / {grad_accum} (Effective: {per_device_batch_size * grad_accum})")
    print(f"• LoRA Rank / Alpha:       {lora_cfg['lora']['r']} / {lora_cfg['lora']['lora_alpha']}")
    print(f"• Checkpoint Destination:  {output_dir}")

    # 3. Import Training Libraries
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
        from peft import prepare_model_for_kbit_training, get_peft_model
        from datasets import load_dataset
        from trl import SFTTrainer
    except ImportError as e:
        print(f"[!] MISSING DEPENDENCY: {str(e)}")
        print("    Please run: pip install -r ai/llm/requirements.txt")
        sys.exit(1)

    # 4. Load Tokenizer
    print("\n[Step 1/5] Loading Tokenizer with ChatML template...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        padding_side="right",
        use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 5. Load Datasets
    print("[Step 2/5] Ingesting ChatML Formatted Datasets...")
    train_file = dataset_dir / "train_chatml.jsonl"
    val_file = dataset_dir / "validation_chatml.jsonl"

    if not train_file.exists():
        print(f"[!] Training data missing: {train_file}. Running dataset preparation script...")
        from ai.llm.scripts.prepare_dataset import main as prep_main
        prep_main()

    dataset = load_dataset("json", data_files={
        "train": str(train_file),
        "validation": str(val_file)
    })
    print(f"  ✓ Ingested {len(dataset['train'])} training examples, {len(dataset['validation'])} validation examples.")

    # 6. Load Base Model in 4-bit NF4
    compute_dtype = get_compute_dtype()
    bnb_config = create_bnb_config(compute_dtype) if torch.cuda.is_available() else None

    print(f"[Step 3/5] Loading 4-bit Base Model with NF4 Quantization (dtype: {compute_dtype})...")
    load_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
        "torch_dtype": compute_dtype,
    }
    if torch.cuda.is_available():
        load_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        **load_kwargs
    )

    if torch.cuda.is_available():
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=training_cfg["training"].get("gradient_checkpointing", True)
        )

    # 7. Apply PEFT LoRA Adapter
    print("[Step 4/5] Injecting LoRA Adapter Configuration...")
    peft_lora_config = create_lora_config(lora_cfg)
    model = get_peft_model(model, peft_lora_config)
    model.print_trainable_parameters()

    # 8. Dry-Run / Forward-Pass Memory Check
    if args.dry_run:
        print("\n" + "=" * 65)
        print(" [DRY-RUN MODE] Performing Forward Pass Memory Verification...")
        test_text = "<|im_start|>system\nYou are MedReport AI.<|im_end|>\n<|im_start|>user\nTest modality input.<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(test_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        
        if torch.cuda.is_available():
            allocated_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
            reserved_gb = round(torch.cuda.memory_reserved(0) / (1024**3), 2)
            print(f"  ✓ Forward pass succeeded.")
            print(f"  ✓ VRAM Allocated: {allocated_gb} GB | VRAM Reserved: {reserved_gb} GB")
        else:
            print("  ✓ Forward pass succeeded on CPU.")
        print("✓ DRY-RUN COMPLETE. System and LoRA configuration fully compatible.")
        print("=" * 65)
        return

    # 9. Format ChatML for SFTTrainer
    def formatting_prompts_func(example):
        output_texts = []
        for msgs in example["messages"]:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            output_texts.append(text)
        return output_texts

    # 10. Check for checkpoint recovery
    resume_checkpoint = None
    if args.resume or training_cfg["training"].get("resume_from_checkpoint", True):
        latest = find_latest_checkpoint(output_dir)
        if latest:
            resume_checkpoint = latest
            print(f"• Found existing checkpoint to resume from: {resume_checkpoint}")

    # 11. Configure Training Arguments (Version-Safe Parameter Construction)
    import inspect
    sig = inspect.signature(TrainingArguments.__init__).parameters

    training_args_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": per_device_batch_size,
        "per_device_eval_batch_size": training_cfg["training"].get("per_device_eval_batch_size", 1),
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "weight_decay": training_cfg["training"].get("weight_decay", 0.01),
        "lr_scheduler_type": training_cfg["training"].get("lr_scheduler_type", "cosine"),
        "logging_steps": training_cfg["training"].get("logging_steps", 5),
        "save_strategy": "steps",
        "save_steps": 25,
        "save_total_limit": 3,
        "optim": "paged_adamw_8bit",
        "fp16": False,  # Disabled on T4 QLoRA to prevent GradScaler crash
        "bf16": (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
        "gradient_checkpointing": training_cfg["training"].get("gradient_checkpointing", True),
        "seed": training_cfg["training"].get("seed", 42),
        "report_to": "none"
    }

    # Warmup compatibility: warmup_ratio vs warmup_steps
    if "warmup_ratio" in sig:
        training_args_kwargs["warmup_ratio"] = training_cfg["training"].get("warmup_ratio", 0.05)
    elif "warmup_steps" in sig:
        training_args_kwargs["warmup_steps"] = 5

    # Eval strategy compatibility: eval_strategy vs evaluation_strategy
    if "eval_strategy" in sig:
        training_args_kwargs["eval_strategy"] = "steps"
        training_args_kwargs["eval_steps"] = 25
    elif "evaluation_strategy" in sig:
        training_args_kwargs["evaluation_strategy"] = "steps"
        training_args_kwargs["eval_steps"] = 25

    filtered_args = {k: v for k, v in training_args_kwargs.items() if k in sig}
    training_args = TrainingArguments(**filtered_args)

    sft_sig = inspect.signature(SFTTrainer.__init__).parameters
    sft_kwargs = {
        "model": model,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset["validation"],
        "args": training_args
    }

    # Model was already converted with get_peft_model above. If not already wrapped, attach peft_config.
    from peft import PeftModel
    if not isinstance(model, PeftModel) and "peft_config" in sft_sig:
        sft_kwargs["peft_config"] = peft_lora_config

    # TRL >= 0.12 uses 'processing_class'; older releases use 'tokenizer'
    if "processing_class" in sft_sig:
        sft_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sft_sig:
        sft_kwargs["tokenizer"] = tokenizer

    if "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = max_seq_length

    filtered_sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_sig}
    trainer = SFTTrainer(**filtered_sft_kwargs)

    # Ensure all trainable LoRA parameters are float32 for clean optimizer updates
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)

    # 12. Execute Fine-Tuning
    print("\n[Step 5/5] Launching QLoRA Fine-Tuning on GPU...")
    start_time = datetime.now(timezone.utc)
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)

    # 13. Save Trained LoRA Adapter
    final_adapter_dir = output_dir / "final_adapter"
    print(f"\n• Saving fine-tuned PEFT adapter to: {final_adapter_dir}")
    trainer.model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    # 14. Save Metadata & Training Provenance
    meta = {
        "base_model_id": model_id,
        "adapter_name": "medreport-qwen3-4b",
        "training_completed_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": (datetime.now(timezone.utc) - start_time).total_seconds(),
        "train_loss": train_result.training_loss,
        "epochs_completed": num_epochs,
        "sequence_length": max_seq_length,
        "batch_size_effective": per_device_batch_size * grad_accum,
        "lora_r": lora_cfg["lora"]["r"],
        "lora_alpha": lora_cfg["lora"]["lora_alpha"],
        "hardware": device_name
    }
    with open(final_adapter_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("✓ FINE-TUNING SUCCESSFULLY COMPLETED.")
    print("=" * 65)

    cleanup_gpu_memory()

if __name__ == "__main__":
    main()

