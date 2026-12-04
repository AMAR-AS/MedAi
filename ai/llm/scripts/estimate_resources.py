#!/usr/bin/env python3
"""
GPU Resource & VRAM Estimator for QLoRA Training (Colab Free Optimized).
Calculates theoretical and empirical VRAM footprints for Qwen3-4B under 4-bit NF4 quantization.
Assesses safety margins for 15.3 GB (T4) or other Google Colab GPU runtimes.
"""

import sys
import math

def estimate_qlora_memory(
    param_count_billions: float = 4.0,
    quant_bits: int = 4,
    lora_r: int = 8,
    seq_len: int = 512,
    batch_size: int = 1,
    gradient_checkpointing: bool = True,
    optimizer_type: str = "paged_adamw_8bit"
) -> dict:
    """
    Returns itemized memory breakdown in gigabytes (GB).
    """
    # 1. Base Model Weights in 4-bit: 0.5 bytes per parameter + ~15% bnb overhead
    base_model_weights_gb = (param_count_billions * 1e9 * (quant_bits / 8)) / (1024**3)
    bnb_quant_overhead_gb = base_model_weights_gb * 0.15
    total_base_model_gb = base_model_weights_gb + bnb_quant_overhead_gb

    # 2. LoRA Adapter Trainable Weights:
    # rank 8 on 7 projection matrices: q, k, v, o, gate, up, down
    # hidden_dim ~ 2560 for 4B, 32 layers
    # ~25M to 35M parameters, stored in float32 / bfloat16
    lora_params_millions = 28.0
    lora_weights_gb = (lora_params_millions * 1e6 * 2) / (1024**3) # 2 bytes per param (bf16/fp16)

    # 3. Optimizer States:
    # paged_adamw_8bit stores 1 byte per state + paging to CPU if needed
    # For ~28M trainable LoRA params, optimizer memory is tiny: ~56 MB
    optimizer_gb = (lora_params_millions * 1e6 * 2) / (1024**3)

    # 4. Gradients:
    # Only computed for LoRA weights: ~28M * 2 bytes = ~56 MB
    gradients_gb = (lora_params_millions * 1e6 * 2) / (1024**3)

    # 5. Activations:
    # With gradient checkpointing enabled, activations are recomputed during backward pass.
    # For seq_len = 512, batch_size = 1, hidden_size = 2560, layers = 32:
    # Activations footprint is approximately 0.8 GB to 1.5 GB.
    # Without gradient checkpointing, it would be ~5.5 GB.
    if gradient_checkpointing:
        activations_gb = 0.95
    else:
        activations_gb = 4.80

    # 6. PyTorch CUDA context, workspace, and fragmentation overhead: ~1.0 GB to 1.5 GB
    cuda_context_gb = 1.20

    peak_vram_gb = total_base_model_gb + lora_weights_gb + optimizer_gb + gradients_gb + activations_gb + cuda_context_gb

    return {
        "param_count_b": param_count_billions,
        "quant_bits": quant_bits,
        "lora_r": lora_r,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "gradient_checkpointing": gradient_checkpointing,
        "base_model_gb": round(total_base_model_gb, 2),
        "lora_weights_gb": round(lora_weights_gb, 3),
        "optimizer_gb": round(optimizer_gb, 3),
        "gradients_gb": round(gradients_gb, 3),
        "activations_gb": round(activations_gb, 2),
        "cuda_context_gb": round(cuda_context_gb, 2),
        "estimated_peak_vram_gb": round(peak_vram_gb, 2)
    }

def main():
    print("=" * 65)
    print(" MedReport AI — Colab Free GPU VRAM Estimator")
    print("=" * 65)

    # Detect live GPU if torch CUDA is available
    live_gpu_name = "None (Simulated Colab Free T4)"
    live_vram_gb = 15.3 # Standard Colab T4
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            live_gpu_name = props.name
            live_vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    est = estimate_qlora_memory(
        param_count_billions=4.0,
        quant_bits=4,
        lora_r=8,
        seq_len=512,
        batch_size=1,
        gradient_checkpointing=True
    )

    print(f"• Target Model:               Qwen/Qwen3-4B (~4.0 Billion parameters)")
    print(f"• Quantization:               4-bit NF4 with double quantization")
    print(f"• Adapter:                    LoRA rank 8, alpha 16 (all linear modules)")
    print(f"• Sequence Length:            512 tokens (Colab Free baseline)")
    print(f"• Batch Size:                 1 per device (Gradient accumulation: 8)")
    print(f"• Gradient Checkpointing:     ENABLED")
    print("-" * 65)
    print("• Itemized Memory Breakdown:")
    print(f"  1. 4-bit Base Model Weights: {est['base_model_gb']:>6.2f} GB")
    print(f"  2. LoRA Adapter Parameters:  {est['lora_weights_gb']:>6.2f} GB (~28M params)")
    print(f"  3. Paged 8-bit Optimizer:    {est['optimizer_gb']:>6.2f} GB")
    print(f"  4. Backprop Gradients:       {est['gradients_gb']:>6.2f} GB")
    print(f"  5. Forward Activations:      {est['activations_gb']:>6.2f} GB (Checkpointed)")
    print(f"  6. CUDA Context & Workspace: {est['cuda_context_gb']:>6.2f} GB")
    print("-" * 65)
    print(f"• ESTIMATED PEAK VRAM:         {est['estimated_peak_vram_gb']:>6.2f} GB")
    print(f"• Active/Target GPU:          {live_gpu_name} ({live_vram_gb} GB VRAM)")
    
    margin_gb = live_vram_gb - est["estimated_peak_vram_gb"]
    print(f"• Available Safety Margin:    {margin_gb:>6.2f} GB")

    if margin_gb >= 3.0:
        print("✓ FEASIBILITY: EXCELLENT. Sufficient headroom to run training safely without OOM.")
    elif margin_gb >= 1.0:
        print("✓ FEASIBILITY: MODERATE. Training will run, but monitor memory spike during evaluation.")
    else:
        print("✗ FEASIBILITY: HIGH RISK OF OOM. Reduce sequence length or switch to Qwen2.5-1.5B.")

    print("=" * 65)

if __name__ == "__main__":
    main()

