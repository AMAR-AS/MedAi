import io
import pytest
from PIL import Image, ImageDraw
from backend.app.services.xray_service import analyze_xray

@pytest.fixture
def sample_xray_bytes():
    # Create a 224x224 synthetic chest radiograph with dark lung fields and ribs
    img = Image.new("RGB", (224, 224), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    # Draw left and right lung zones
    draw.ellipse([30, 40, 95, 180], fill=(60, 60, 60))
    draw.ellipse([125, 40, 190, 180], fill=(70, 70, 70))
    # Add a focal infiltrate/opacity patch in lower right lung zone
    draw.ellipse([140, 120, 180, 160], fill=(180, 180, 180))
    # Heart silhouette
    draw.ellipse([80, 100, 145, 180], fill=(130, 130, 130))
    
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def test_xray_analysis_returns_findings_and_gradcam(sample_xray_bytes):
    result = analyze_xray(sample_xray_bytes)
    assert "findings" in result
    assert isinstance(result["findings"], list)
    assert len(result["findings"]) > 0
    
    labels = [f["label"] for f in result["findings"]]
    assert any(label in ["Pneumonia", "Cardiomegaly", "Infiltration", "Normal"] for label in labels)
    
    assert "heatmap_base64" in result
    assert result["heatmap_base64"].startswith("data:image/png;base64,")
    assert "quality_adequate" in result
    assert isinstance(result["quality_adequate"], bool)
    assert "uncertainty_flag" in result
    assert isinstance(result["uncertainty_flag"], bool)
    assert "top_finding" in result

def test_xray_low_quality_detection():
    # Blurry or blank image triggers quality check
    blank_img = Image.new("RGB", (50, 50), color=(0, 0, 0))
    buf = io.BytesIO()
    blank_img.save(buf, format="PNG")
    result = analyze_xray(buf.getvalue())
    assert result["quality_adequate"] is False or result["uncertainty_flag"] is True

