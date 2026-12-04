#!/usr/bin/env python3
"""
Dataset Preparation & ChatML Formatter for MedReport AI.
Transforms validated JSONL records into official Qwen ChatML conversational pairs:
<|im_start|>system
You are MedReport AI, an evidence-grounded clinical decision-support assistant...
<|im_end|>
<|im_start|>user
[Instruction + Formatted Clinical JSON Input]
<|im_end|>
<|im_start|>assistant
[Structured Clinical Report JSON Output]
<|im_end|>

Ensures non-thinking mode (no hidden CoT tags in training targets) so the model directly
outputs schema-compliant structured clinical reports.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List

SYSTEM_PROMPT = (
    "You are MedReport AI, a specialized clinical decision-support assistant. "
    "Your duty is to generate structured, evidence-grounded preliminary clinical reports "
    "from upstream validated deep learning diagnostic observations and laboratory extractions. "
    "Strict Rules:\n"
    "1. Base all findings strictly on the supplied input evidence. Never invent clinical entities or diagnoses.\n"
    "2. Explicitly communicate uncertainties, technical limitations, and image quality warnings.\n"
    "3. Highlight that every preliminary report draft requires mandatory review, amendment, and sign-off by a qualified licensed physician.\n"
    "4. Return strictly valid JSON conforming to the MedReport schema without markdown backticks or commentary."
)

def format_record_to_chatml(record: dict) -> dict:
    """
    Converts a single instruction-input-output record into standard ChatML messages list.
    """
    instruction = record.get("instruction", "Generate a preliminary structured clinical report from the supplied validated AI findings.")
    raw_input = record.get("input", {})
    raw_output = record.get("output", {})

    user_content = f"{instruction}\n\nSupplied Diagnostic Evidence:\n{json.dumps(raw_input, indent=2)}"
    assistant_content = json.dumps(raw_output, indent=2)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]

    return {
        "messages": messages,
        "modality": raw_input.get("modality", "unknown"),
        "raw_input": raw_input,
        "raw_output": raw_output
    }

def process_split(input_path: Path, output_path: Path) -> dict:
    if not input_path.exists():
        return {"file": input_path.name, "count": 0, "status": "FILE_NOT_FOUND"}

    formatted_records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            record = json.loads(line_str)
            chatml_entry = format_record_to_chatml(record)
            formatted_records.append(chatml_entry)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in formatted_records:
            f.write(json.dumps(entry) + "\n")

    return {
        "file": input_path.name,
        "count": len(formatted_records),
        "output": str(output_path),
        "status": "SUCCESS"
    }

def main():
    base_dir = Path(__file__).resolve().parent.parent / "datasets"
    processed_dir = base_dir / "processed"

    splits = ["train", "validation", "test"]
    print("=" * 65)
    print(" MedReport AI — ChatML Conversation Formatter & Dataset Builder")
    print("=" * 65)

    stats = []
    for s in splits:
        in_p = base_dir / f"{s}.jsonl"
        out_p = processed_dir / f"{s}_chatml.jsonl"
        res = process_split(in_p, out_p)
        stats.append(res)
        print(f"• Processed [{s}.jsonl] -> {res['count']} ChatML records written to {out_p.name}")

    print("\n✓ Sample Formatted Conversation Preview (User Prompt -> Assistant JSON):")
    sample_file = processed_dir / "train_chatml.jsonl"
    if sample_file.exists():
        with open(sample_file, "r", encoding="utf-8") as f:
            first_line = f.readline()
            if first_line:
                sample_entry = json.loads(first_line)
                print(f"--- SYSTEM: ---\n{sample_entry['messages'][0]['content'][:120]}...")
                print(f"--- USER: ---\n{sample_entry['messages'][1]['content'][:150]}...")
                print(f"--- ASSISTANT: ---\n{sample_entry['messages'][2]['content'][:150]}...")

    print("=" * 65)
    print("✓ Dataset preparation complete. Processed splits ready for Hugging Face datasets.")

if __name__ == "__main__":
    main()

