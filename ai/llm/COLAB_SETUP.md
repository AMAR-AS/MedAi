# Google Colab Free Setup & Training Workflow Guide

This guide details how to train the **MedReport AI** Large Language Model adapter using Google Colab Free hosted NVIDIA GPUs while developing and maintaining the codebase locally in **Google Antigravity IDE**.

---

## 1. Hardware Separation Architecture

- **Local Machine (Intel Core 5 210H, 16 GB DDR5, Windows 11):**
  - Used for code authoring, git version control, API development, frontend testing, and dataset validation.
  - No CUDA GPU is present; do NOT attempt 4B model fine-tuning locally.
- **Google Colab (Hosted Cloud NVIDIA GPU — T4 / V100 / L4):**
  - Used exclusively for 4-bit QLoRA fine-tuning, gradient backpropagation, and base-vs-adapter comparative evaluation.
  - Persistent storage via Google Drive (`/content/drive/MyDrive/MedReportAI/`).

```
+-----------------------------------+        +-----------------------------------+
|      LOCAL WINDOWS 11 MACHINE     |        |      GOOGLE COLAB CLOUD RUNTIME   |
|                                   |        |                                   |
|   Google Antigravity IDE          |        |   Hosted NVIDIA GPU (T4 / V100)   |
|   • Code editing & Git repo       | Upload |   • 4-bit NF4 Quantization        |
|   • Dataset validation scripts    | =====> |   • QLoRA Fine-Tuning (r=8, a=16) |
|   • Notebook creation & updates   |        |   • Evaluation & Dry-Runs         |
+-----------------------------------+        +-----------------------------------+
                 ^                                             |
                 |                                             v
                 | Download Adapter            +-----------------------------------+
                 +============================ |          GOOGLE DRIVE             |
                                               |                                   |
                                               |  /MyDrive/MedReportAI/            |
                                               |  ├── checkpoints/                 |
                                               |  ├── adapters/medreport-qwen3-4b/ |
                                               |  └── evaluation/                  |
                                               +-----------------------------------+
```

---

## 2. Step-by-Step Execution Workflow

### Step 1: Open the Notebook in Google Colab
1. Open your browser and navigate to [Google Colab](https://colab.research.google.com).
2. Click **File** -> **Upload notebook**.
3. Select `ai/llm/notebooks/medreport_qlora_training.ipynb` from your local MedReport AI repository.
4. Alternatively, push your branch to GitHub and open via the GitHub tab in Colab.

### Step 2: Select Hosted GPU Runtime (CRITICAL)
> **WARNING:** Never select "Connect to local runtime". That executes code on your local laptop CPU, violating the hardware architecture.

1. In Google Colab, click **Runtime** in the top menu -> **Change runtime type**.
2. Under **Hardware accelerator**, select **T4 GPU** (standard on Colab Free).
3. Ensure **Runtime shape** is set to **Standard**.
4. Click **Save**.

### Step 3: Configure Hugging Face Secrets (Optional for Hub Upload)
1. In Colab's left sidebar, click the **Secrets** icon (the Key symbol).
2. Add a new secret:
   - Name: `HF_TOKEN`
   - Value: Your Hugging Face user access token (with `read` or `write` permissions).
3. Toggle the switch to **Grant notebook access**.

### Step 4: Mount Google Drive for Persistence
Execute Cell 3 in the notebook. Follow the authorization prompt to allow Colab to read and write to your Google Drive. All checkpoints, downloaded model weights, and the final adapter will be stored persistently in:
```
/content/drive/MyDrive/MedReportAI/
```

### Step 5: Execute Cells in Order
Run the cells sequentially from Cell 1 through Cell 11:
1. **Cell 1:** Verifies CUDA availability and reports GPU VRAM (typically 15.3 GB for T4).
2. **Cell 2 & 3:** Installs compatible libraries and mounts Google Drive.
3. **Cell 4:** Authenticates with Hugging Face Hub securely.
4. **Cell 5 & 6:** Sets Colab Free parameters (Batch size = 1, Sequence length = 512, LoRA rank = 8) and ingests validated ChatML datasets.
5. **Cell 7 & 8:** Loads the official Qwen tokenizer and 4-bit NF4 quantized base model.
6. **Cell 9:** Injects LoRA trainable adapter parameters (~28M trainable weights).
7. **Cell 10:** Performs a **dry-run forward pass** and measures active VRAM allocation.
8. **Cell 11:** Displays the training configuration summary. **Review this summary before proceeding.**
9. **Cell 12:** Runs QLoRA training and saves checkpoints every 25 steps.
10. **Cell 13 & 14:** Saves the final adapter weights to Google Drive and runs zero-shot vs fine-tuned comparative evaluation.

---

## 3. Retrieving the Trained Adapter into Antigravity

Once training finishes in Colab:
1. Open Google Drive in your browser or desktop sync.
2. Navigate to `MyDrive/MedReportAI/adapters/medreport-qwen3-4b/`.
3. Download the folder contents (`adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, etc.).
4. Place them in your local repository at:
   ```
   ai/llm/artifacts/checkpoints/medreport-qwen3-4b/final_adapter/
   ```
5. You can now run local inference and evaluation scripts directly from Antigravity!

---

## 4. Colab Free Troubleshooting & FAQ

| Issue | Cause | Resolution |
| :--- | :--- | :--- |
| **CUDA out of memory (OOM)** | Sequence length or batch size too large | Ensure batch size is `1` and sequence length is `512`. Gradient checkpointing MUST be enabled. |
| **Session Disconnected** | Colab 12-hour session timeout or idle timeout | Re-run Cells 1-11. Cell 12 will automatically detect `checkpoint-*` in Drive and resume without restarting from step 0. |
| **Model re-downloading** | Cache directory not mapped to persistent storage | The notebook sets `os.environ["HF_HOME"] = "/content/drive/MyDrive/MedReportAI/cache/huggingface"`. Model weights are downloaded only once. |
| **Slow Training on T4** | Paged AdamW or unquantized float32 gradients | Colab Free uses `paged_adamw_8bit` and `torch.float16`. Expected duration for 3 epochs on 24 samples: ~4-6 minutes. |

