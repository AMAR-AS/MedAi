from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict

class PatientBase(BaseModel):
    mrn: str = Field(..., description="Medical Record Number")
    full_name: str
    age: int
    gender: str
    medical_history: Optional[str] = None

class PatientCreate(PatientBase):
    pass

class PatientResponse(PatientBase):
    id: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
