"""
Pydantic Schemas for MedReport AI Large Language Model Integration.
Defines contracts for fine-tuned model information, structured report generation,
and clinical QA validation.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict

class ModelInformationResponse(BaseModel):
    status: str = "operational"
    base_model: str = "Qwen/Qwen3-4B"
    adapter_name: str = "medreport-qwen3-4b"
    adapter_installed: bool = True
    adapter_path: Optional[str] = None
    training_hardware: Optional[str] = "Tesla T4 (Google Colab)"
    training_loss: Optional[float] = 2.9975
    epochs_completed: Optional[int] = 3
    lora_r: Optional[int] = 8
    lora_alpha: Optional[int] = 16
    training_completed_at: Optional[str] = None
    inference_device: str = "CPU (Hybrid Dev) / CUDA (Cloud GPU)"
    supported_modalities: List[str] = [
        "Chest Radiography (CXR)",
        "Brain MRI (Neuro-Oncology)",
        "12-Lead ECG",
        "Clinical Laboratory Analysis",
        "Multimodal Synthesis"
    ]

    model_config = ConfigDict(from_attributes=True)

class GenerateReportRequest(BaseModel):
    examination_id: Optional[str] = None
    patient_reference: Optional[str] = "MRN-2026-UNKNOWN"
    indication: Optional[str] = "Multimodal Clinical Diagnostic Evaluation"
    findings: Dict[str, Any] = Field(default_factory=dict)
    use_fine_tuned_adapter: bool = True

class ReportValidationRequest(BaseModel):
    report_dict: Dict[str, Any]
    source_data: Dict[str, Any]

class ReportValidationResponse(BaseModel):
    is_valid: bool
    qa_status: str
    hallucination_flags: List[str] = Field(default_factory=list)
    missing_sections: List[str] = Field(default_factory=list)
    consistency_warnings: List[str] = Field(default_factory=list)
    source_citations: List[Dict[str, Any]] = Field(default_factory=list)
    validation_timestamp: str

class LLMHealthResponse(BaseModel):
    status: str
    engine: str
    adapter_loaded: bool
    hardware_accelerator: str
    active_memory_mb: float = 0.0

