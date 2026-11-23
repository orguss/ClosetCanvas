"""Run the shared PaddleOCR engine that converts product images into text."""

import logging
from functools import lru_cache

from paddleocr import PaddleOCR

logger = logging.getLogger(__name__)


# PaddleOCR is an optical character recognition library for extracting text from images.
# It supports multilingual text detection and recognition using deep learning models.
@lru_cache(maxsize=1)
def _get_ocr() -> PaddleOCR:
    return PaddleOCR(
        lang="en",
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
    )


def extract_text_from_image(image) -> str | None:
    """Run PaddleOCR against an image path, URL, or numpy array and return the
    recognized text joined into a single string, or '' if none was found.

    Returns None when OCR on the image raises. Engine construction errors propagate, so a
    broken OCR install fails the job.
    """
    ocr = _get_ocr()
    try:
        results = ocr.predict(image)
        texts = []
        for result in results:
            texts.extend(result["rec_texts"])
        return " ".join(texts)
    except Exception:
        logger.exception("OCR failed for image: %r", image)
        return None
