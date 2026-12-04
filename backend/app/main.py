"""
MedReport AI — FastAPI application entrypoint.
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.core.security import check_rate_limit, AUTH_ENFORCE
from backend.app.db.database import Base, engine
from backend.app.api.patients import router as patients_router
from backend.app.api.examinations import router as examinations_router
from backend.app.api.reports import router as reports_router
from backend.app.api.auth import router as auth_router
from backend.app.api.llm import router as llm_router
from backend.app.api.datasets_api import router as datasets_router
from backend.app.api.v1_studies import router as v1_studies_router
from backend.app.api.review_protocol import router as review_protocol_router
from backend.app.services.llm_service import is_adapter_installed

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Multimodal medical analysis and clinical report generation — "
        "RESEARCH PROTOTYPE ONLY. Not a medical device. Not for clinical diagnosis."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limit_and_security_headers(request: Request, call_next):
    # Skip rate limit for docs/openapi
    path = request.url.path
    if not path.startswith(("/docs", "/openapi", "/redoc")):
        try:
            check_rate_limit(request)
        except Exception as exc:
            if hasattr(exc, "status_code"):
                return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
            raise
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-MedReport-Research-Only"] = "true"
    return response


app.include_router(auth_router, prefix=settings.API_V1_STR)
app.include_router(patients_router, prefix=settings.API_V1_STR)
app.include_router(examinations_router, prefix=settings.API_V1_STR)
app.include_router(reports_router, prefix=settings.API_V1_STR)
app.include_router(llm_router, prefix=settings.API_V1_STR)
app.include_router(datasets_router)
app.include_router(v1_studies_router)
app.include_router(review_protocol_router, prefix=settings.API_V1_STR)


@app.get("/api/health")
def health_check():
    from pathlib import Path
    brats_ckpt = Path("storage/checkpoints/brats_bundle/brats_mri_segmentation/models/model.pt")
    return {
        "status": "online",
        "system": "MedReport AI",
        "version": "2.0.0",
        "intended_use": "Research prototype only — not for clinical diagnosis",
        "auth_enforce": AUTH_ENFORCE,
        "modalities": {
            "chest_xray": {"engine": "TorchXRayVision DenseNet-121", "status": "real_pretrained"},
            "brain_mri": {
                "engine": "MONAI SegResNet BraTS 2018",
                "status": "brats_weights_loaded" if brats_ckpt.exists() else "weights_missing",
                "note": "Single-slice inputs use 4-channel pseudo-volume; prefer multi-modal NIfTI",
            },
            "ecg": {"engine": "ResNet1D + Pan-Tompkins", "status": "checkpoint_present_unverified"},
            "laboratory": {"engine": "EasyOCR + LOINC ranges", "status": "real_ocr"},
        },
        "llm_adapter_active": is_adapter_installed(),
        "llm_path": "template+RAG" if not is_adapter_installed() else "lora_adapter",
        "disclaimer": (
            "Outputs require qualified clinician review. "
            "Not FDA/CE cleared. No autonomous diagnostic use."
        ),
    }
