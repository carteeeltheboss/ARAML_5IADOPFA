# ==============================================================================
# OCR Processor — Tesseract wrapper for image-to-text extraction
# ==============================================================================

from __future__ import annotations

import logging
from pathlib import Path

import pytesseract
from PIL import Image

from src.config import TESSERACT_CMD, TESSERACT_LANG

logger = logging.getLogger(__name__)

# Point pytesseract at the correct binary
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def extract_text_from_image(image_path: Path) -> str:
    """Run Tesseract OCR on a single image and return the extracted text.

    Args:
        image_path: Absolute or relative path to a supported image file.

    Returns:
        Extracted text as a string. Empty string on failure.
    """
    try:
        with Image.open(image_path) as img:
            # Convert to RGB in case of RGBA / palette images
            if img.mode not in ("L", "RGB"):
                img = img.convert("RGB")
            text: str = pytesseract.image_to_string(img, lang=TESSERACT_LANG)
        text = text.strip()
        if text:
            logger.info(
                "OCR extracted %d chars from %s", len(text), image_path.name
            )
        else:
            logger.warning("OCR returned empty text for %s", image_path.name)
        return text
    except Exception:
        logger.exception("OCR failed for %s", image_path.name)
        return ""
