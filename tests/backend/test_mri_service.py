import io
import pytest
from PIL import Image, ImageDraw
from backend.app.services.mri_service import analyze_mri

@pytest.fixture
def sample_mri_tumor_bytes():
    # Create 256x256 synthetic axial brain MRI slice
    img = Image.new("RGB", (256, 256), color=(10, 10, 15))
    draw = ImageDraw.Draw(img)
    # Skull outline (outer bright ring)
    draw.ellipse([28, 20, 228, 236], outline=(180, 180, 190), width=4)
    # Brain tissue / parenchyma (medium gray)
    draw.ellipse([34, 26, 222, 230], fill=(85, 85, 95))
    # Ventricles (dark butterfly shape in center)
    draw.polygon([(118, 90), (128, 140), (124, 160), (120, 110)], fill=(20, 20, 25))
    draw.polygon([(138, 90), (128, 140), (132, 160), (136, 110)], fill=(20, 20, 25))
    # Hyperintense lesion / tumor in right parietal-temporal region (bright mass with necrotic core)
    draw.ellipse([145, 65, 195, 115], fill=(225, 230, 240))
    draw.ellipse([160, 80, 180, 100], fill=(130, 130, 145))  # central necrosis
    
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

@pytest.fixture
def sample_mri_normal_bytes():
    img = Image.new("RGB", (256, 256), color=(10, 10, 15))
    draw = ImageDraw.Draw(img)
    draw.ellipse([28, 20, 228, 236], outline=(180, 180, 190), width=4)
    draw.ellipse([34, 26, 222, 230], fill=(85, 85, 95))
    # Normal ventricles
    draw.polygon([(118, 90), (128, 140), (124, 160), (120, 110)], fill=(20, 20, 25))
    draw.polygon([(138, 90), (128, 140), (132, 160), (136, 110)], fill=(20, 20, 25))
    
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def test_mri_analysis_detects_tumor_and_generates_mask(sample_mri_tumor_bytes):
    result = analyze_mri(sample_mri_tumor_bytes)
    assert result["tumor_detected"] is True
    assert result["tumor_type"] in ["Glioma", "Meningioma", "Pituitary"]
    assert result["tumor_confidence"] >= 0.70
    assert result["tumor_area_cm2"] > 0.0
    assert result["estimated_volume_cm3"] > 0.0
    assert result["mask_base64"].startswith("data:image/png;base64,")
    assert result["quality_adequate"] is True
    assert "metrics" in result

def test_mri_analysis_normal_slice(sample_mri_normal_bytes):
    result = analyze_mri(sample_mri_normal_bytes)
    assert result["tumor_detected"] is False
    assert result["tumor_type"] is None
    assert result["tumor_area_cm2"] == 0.0

