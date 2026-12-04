"""
Evidence-Grounded Clinical Report Generation Service.
Invokes fine-tuned Qwen3-4B adapter, performs deterministic generation,
and parses/validates structured preliminary report JSON.
"""

import json
import re
from typing import Dict, Any, Optional
from datetime import datetime, timezone
from pathlib import Path

from ai.llm.inference.load_model import MedReportLLMManager
from ai.llm.scripts.prepare_dataset import SYSTEM_PROMPT

def clean_json_output(raw_text: str) -> dict:
    """
    Strips accidental markdown code blocks and extracts cleanly formed JSON.
    """
    text = raw_text.strip()
    if "```json" in text:
        text = text.split("```json")[-1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[-1].split("```")[0].strip()

    # Locate first { and last }
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1:
        text = text[start_idx:end_idx + 1]

    return json.loads(text)

def generate_preliminary_report(
    findings_payload: Dict[str, Any],
    adapter_path: Optional[str] = None,
    temperature: float = 0.1,
    max_new_tokens: int = 512
) -> Dict[str, Any]:
    """
    Executes LLM inference over validated upstream multimodal findings.
    Returns structured preliminary clinical report dict.
    """
    manager = MedReportLLMManager.get_instance()
    model, tokenizer = manager.load(adapter_path=adapter_path)

    instruction = "Generate a preliminary structured clinical report from the supplied validated AI findings."
    user_prompt = f"{instruction}\n\nSupplied Diagnostic Evidence:\n{json.dumps(findings_payload, indent=2)}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    import torch
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=(temperature > 0.0),
            top_p=0.9,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode only the generated new tokens
    prompt_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][prompt_length:]
    raw_response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # Parse and validate JSON
    try:
        report_json = clean_json_output(raw_response)
        parse_status = "SUCCESS"
    except Exception as e:
        report_json = {
            "error": "Failed to parse structured JSON from LLM generation",
            "raw_output": raw_response,
            "modality": findings_payload.get("modality", "unknown"),
            "summary": "Report synthesis failed to return valid schema JSON.",
            "review_status": "error_generation_malformed"
        }
        parse_status = "JSON_PARSE_ERROR"

    # Attach model information and audit metadata
    report_json["model_information"] = {
        "base_model": manager.metadata["base_model"],
        "has_fine_tuned_adapter": manager.metadata["has_fine_tuned_adapter"],
        "adapter_path": manager.metadata["adapter_path"],
        "parse_status": parse_status,
        "inference_timestamp": datetime.now(timezone.utc).isoformat()
    }

    return report_json

