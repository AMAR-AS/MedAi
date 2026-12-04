#!/usr/bin/env python3
"""
Environment Diagnostic & GPU Verification Tool for MedReport AI.
Inspects Python, PyTorch, CUDA, VRAM, and Hugging Face training dependencies.
Works seamlessly on local development machines (CPU) and cloud GPU instances (Colab).
"""

import sys
import platform
import os
import json

def check_environment() -> dict:
    report = {
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "libraries": {},
        "colab_detected": "google.colab" in sys.modules or os.path.exists("/content"),
        "ready_for_training": False,
        "recommendations": []
    }

    # 1. PyTorch & CUDA Check
    try:
        import torch
        report["libraries"]["torch"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
        
        if torch.cuda.is_available():
            report["gpu_count"] = torch.cuda.device_count()
            for i in range(report["gpu_count"]):
                props = torch.cuda.get_device_properties(i)
                vram_gb = round(props.total_memory / (1024**3), 2)
                report["gpus"].append({
                    "device_id": i,
                    "name": props.name,
                    "total_vram_gb": vram_gb,
                    "major_compute_capability": props.major,
                    "minor_compute_capability": props.minor,
                    "bf16_supported": torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else False
                })
        else:
            report["recommendations"].append(
                "No CUDA GPU detected. For QLoRA fine-tuning, switch to a hosted GPU runtime (e.g. Google Colab T4/V100/A100)."
            )
    except ImportError:
        report["libraries"]["torch"] = "NOT INSTALLED"
        report["recommendations"].append("PyTorch is not installed in the active environment.")

    # 2. Key Hugging Face & Fine-Tuning Libraries
    libs_to_check = [
        "transformers",
        "peft",
        "trl",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "safetensors",
        "huggingface_hub",
        "pydantic"
    ]

    for lib in libs_to_check:
        try:
            mod = __import__(lib)
            report["libraries"][lib] = getattr(mod, "__version__", "INSTALLED")
        except ImportError:
            report["libraries"][lib] = "NOT INSTALLED"

    # 3. Assess Readiness for 4-bit QLoRA
    has_gpu = report["cuda_available"] and len(report["gpus"]) > 0
    has_torch = report["libraries"].get("torch") not in ["NOT INSTALLED", None]
    has_transformers = report["libraries"].get("transformers") not in ["NOT INSTALLED", None]
    has_peft = report["libraries"].get("peft") not in ["NOT INSTALLED", None]
    has_trl = report["libraries"].get("trl") not in ["NOT INSTALLED", None]
    has_bnb = report["libraries"].get("bitsandbytes") not in ["NOT INSTALLED", None]

    if has_gpu and has_torch and has_transformers and has_peft and has_trl and has_bnb:
        report["ready_for_training"] = True
    else:
        missing = [lib for lib, status in report["libraries"].items() if status == "NOT INSTALLED"]
        if missing:
            report["recommendations"].append(f"Install missing dependencies: pip install {' '.join(missing)}")
        if not has_gpu:
            report["recommendations"].append("GPU acceleration required for training.")

    return report

def main():
    report = check_environment()
    print("=" * 60)
    print(" MedReport AI — Hardware & Environment Diagnostic Report")
    print("=" * 60)
    print(f"• Platform:         {report['platform']}")
    print(f"• Python Version:   {report['python_version']}")
    print(f"• Colab Runtime:    {'YES' if report['colab_detected'] else 'NO (Local/Server)'}")
    print(f"• CUDA Available:   {'YES' if report['cuda_available'] else 'NO'}")
    
    if report["cuda_available"]:
        for gpu in report["gpus"]:
            print(f"  - GPU {gpu['device_id']}: {gpu['name']} ({gpu['total_vram_gb']} GB VRAM)")
            print(f"    * Compute Capability: {gpu['major_compute_capability']}.{gpu['minor_compute_capability']}")
            print(f"    * bfloat16 Native:    {'YES' if gpu['bf16_supported'] else 'NO (use fp16)'}")
    else:
        print("  - Notice: Running in CPU mode. Suitable for local validation and lightweight testing.")

    print("\n• Libraries Status:")
    for lib, status in report["libraries"].items():
        status_flag = "✓" if status != "NOT INSTALLED" else "✗"
        print(f"  [{status_flag}] {lib:18}: {status}")

    print("\n• QLoRA Training Ready: " + ("YES" if report["ready_for_training"] else "NO"))
    if report["recommendations"]:
        print("\n• Recommendations / Next Steps:")
        for rec in report["recommendations"]:
            print(f"  ! {rec}")
    print("=" * 60)

    if "--json" in sys.argv:
        print("\n" + json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

