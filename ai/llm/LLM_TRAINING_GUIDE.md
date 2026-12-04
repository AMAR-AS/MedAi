# MedReport AI — LLM Fine-Tuning Guide (QLoRA & Hugging Face)

## 1. Base Model Selection & Architecture

The foundational language model selected for MedReport AI is:
- **Model ID:** `Qwen/Qwen3-4B` (Official Hugging Face Hub: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B))
- **Architecture:** Dense Decoder-Only Transformer (~4.0 Billion parameters)
- **License:** Apache 2.0 (Permissive for research and commercial integration)
- **Native Context Window:** 32,768 tokens (extended up to 131,072 with YaRN)
- **Official Chat Format:** ChatML (`<|im_start|>system...<|im_end|><|im_start|>user...<|im_end|><|im_start|>assistant...<|im_end|>`)

### Why Qwen3-4B?
1. **Exceptional Parameter-to-Performance Ratio:** Outperforms previous-generation 7B models on biomedical reasoning and structured instruction following while fitting comfortably into 15 GB consumer/free cloud GPUs.
2. **Deterministic Non-Thinking Mode:** While Qwen3 supports dual-mode reasoning (`<think>...</think>`), medical report generation requires direct, schema-compliant JSON output without hidden latency or unverifiable chain-of-thought traces. In MedReport AI, training targets strictly isolate the structured clinical JSON response.
3. **Official Quantization Support:** Fully compatible with bitsandbytes 4-bit NF4 and PEFT LoRA adapters.

---

## 2. QLoRA (Quantized Low-Rank Adaptation) Principles

Training full 4B parameters in float32 requires ~32 GB of VRAM for weights alone, plus ~48 GB for AdamW states, making consumer GPU training impossible. QLoRA solves this via three key innovations:

1. **4-Bit NormalFloat (NF4) Quantization:** Weights are quantized into an information-theoretically optimal 4-bit normal distribution, shrinking base model memory from 8 GB to ~2.14 GB.
2. **Double Quantization (DQ):** Quantizes the quantization constants themselves, saving an additional ~0.37 bits per parameter.
3. **Paged Optimizers:** Uses `paged_adamw_8bit` via CUDA unified memory to page optimizer states to system RAM during memory spikes, preventing OOM crashes.
4. **Frozen Base + LoRA Adapters:** The base model weights remain completely frozen in 4-bit. Only low-rank decomposition matrices ($W = W_0 + \Delta W$, where $\Delta W = B \cdot A$ with rank $r=8$) are trained in 16-bit precision (~28M parameters, ~56 MB).

---

## 3. Colab Free Optimized Hyperparameters

| Hyperparameter | Value | Rationale |
| :--- | :--- | :--- |
| **Quantization** | 4-bit NF4 (`bnb_4bit_use_double_quant=True`) | Essential to fit into T4 15.3 GB VRAM |
| **Per-Device Batch Size** | 1 | Eliminates peak forward activation spikes |
| **Gradient Accumulation** | 8 | Yields effective batch size of 8 for stable gradient convergence |
| **Sequence Length** | 512 tokens | Optimal for clinical findings input + structured JSON report |
| **LoRA Rank ($r$)** | 8 | Sufficient capacity for medical formatting without overfitting |
| **LoRA Alpha ($\alpha$)** | 16 | Scaling factor $\alpha / r = 2.0$ |
| **LoRA Dropout** | 0.05 | Prevents co-adaptation of adapter features |
| **Learning Rate** | 2e-4 ($0.0002$) | Standard stable rate for AdamW LoRA fine-tuning |
| **LR Scheduler** | Cosine with 5% warmup | Prevents gradient disruption during early optimization steps |
| **Gradient Checkpointing** | Enabled | Trades ~20% compute speed for ~70% reduction in activation memory |
| **Optimizer** | `paged_adamw_8bit` | Protects against memory fragmentation spikes |

---

## 4. Training Safety Gates & Dry-Run Protocol

Before executing fine-tuning on Colab or remote GPU, MedReport AI enforces a two-tier safety gate:

### Gate 1: Hardware & Memory Dry-Run
Run `train_lora.py` with `--dry-run`:
```bash
python ai/llm/training/train_lora.py --dry-run
```
This loads the 4-bit model, attaches the LoRA adapter, and executes a single synthetic forward pass with sequence length 512. It measures:
- Actual allocated VRAM (`torch.cuda.memory_allocated()`).
- Active reserved VRAM (`torch.cuda.memory_reserved()`).
- Confirms zero CUDA illegal memory access or OOM exceptions.

### Gate 2: Explicit Training Checkpoint
The notebook and script pause execution and display a full summary table. Training begins only when the user explicitly triggers Cell 12 in the notebook or runs without `--dry-run`.

