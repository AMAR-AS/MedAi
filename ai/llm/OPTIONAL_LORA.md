# Optional LoRA Adapter

The production research path is **template + RAG + QA agent**.

To enable a local LoRA adapter:

1. Place files under `ai/llm/artifacts/checkpoints/medreport-qwen3-4b/final_adapter/`:
   - `adapter_config.json`
   - `adapter_model.safetensors` (or `.bin`)
2. Install `transformers`, `peft`, `accelerate`, `safetensors`.
3. Restart the API. `is_adapter_installed()` must return true.
4. `/api/health` will show `llm_path: lora_adapter`.

Without these files the system correctly stays on the template path.
