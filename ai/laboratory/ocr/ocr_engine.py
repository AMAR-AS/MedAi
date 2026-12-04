"""
Optical Character Recognition (OCR) Engine for Laboratory Reports
Supports Scanned PDFs, Direct Image Uploads (PNG/JPG), and Digital PDFs.
"""

import io
import re
from typing import List, Dict, Any, Tuple
import numpy as np
from PIL import Image
from pypdf import PdfReader
import easyocr

class LaboratoryOCREngine:
    """
    Multimodal OCR engine combining digital PDF stream extraction and EasyOCR visual recognition.
    """
    _instance = None
    _reader = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        print("[Lab OCR Engine] Initializing EasyOCR deep learning reader...")
        self.reader = easyocr.Reader(['en'], gpu=False)

    def extract_from_bytes(self, file_bytes: bytes, filename: str = "report.pdf") -> Dict[str, Any]:
        """
        Extracts raw text, line entries, bounding boxes, and OCR confidence metrics.
        """
        is_pdf = filename.lower().endswith(".pdf") or file_bytes.startswith(b"%PDF")
        raw_lines: List[str] = []
        tokens_with_boxes: List[Dict[str, Any]] = []
        extraction_method = "digital_pdf"

        # 1. Attempt digital PDF stream extraction first
        if is_pdf:
            try:
                reader = PdfReader(io.BytesIO(file_bytes))
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        for l in text.splitlines():
                            clean = l.strip()
                            if clean:
                                raw_lines.append(clean)
            except Exception:
                pass

        # 2. If PDF was a scanned raster or had no embedded digital text, or if file is an image
        if len(raw_lines) < 2:
            extraction_method = "easyocr_visual"
            try:
                # Load image from bytes
                pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                img_np = np.array(pil_img)
            except Exception:
                # If it's a PDF without Pillow decode, use fallback text decode
                img_np = None

            if img_np is not None:
                # Run EasyOCR
                ocr_results = self.reader.readtext(img_np)
                
                # Sort OCR tokens by vertical Y position, then horizontal X position
                # ocr_results format: [([[x1,y1],[x2,y2],[x3,y3],[x4,y4]], text, confidence), ...]
                lines_grouped: Dict[int, List[Tuple[float, str, float]]] = {}
                
                for bbox, text, conf in ocr_results:
                    tokens_with_boxes.append({
                        "text": text,
                        "confidence": round(float(conf), 3),
                        "bbox": [[int(pt[0]), int(pt[1])] for pt in bbox]
                    })
                    
                    y_center = (bbox[0][1] + bbox[2][1]) / 2.0
                    x_center = bbox[0][0]
                    # Group items with Y-distance < 12 pixels into same line
                    grouped = False
                    for key_y in lines_grouped:
                        if abs(key_y - y_center) < 14.0:
                            lines_grouped[key_y].append((x_center, text, conf))
                            grouped = True
                            break
                    if not grouped:
                        lines_grouped[int(y_center)] = [(x_center, text, conf)]

                # Reconstruct sorted lines
                sorted_y = sorted(lines_grouped.keys())
                raw_lines = []
                for y_val in sorted_y:
                    tokens_in_line = sorted(lines_grouped[y_val], key=lambda t: t[0])
                    line_str = " ".join([t[1] for t in tokens_in_line])
                    raw_lines.append(line_str)

        # Fallback if still empty: decode text
        if not raw_lines:
            text_fallback = file_bytes.decode("utf-8", errors="ignore")
            raw_lines = [l.strip() for l in text_fallback.splitlines() if l.strip()]
            extraction_method = "utf8_fallback"

        return {
            "raw_lines": raw_lines,
            "raw_text": "\n".join(raw_lines),
            "tokens_with_boxes": tokens_with_boxes,
            "extraction_method": extraction_method,
            "line_count": len(raw_lines)
        }

