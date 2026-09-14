import logging
from functools import lru_cache

from paddleocr import PaddleOCR

logger = logging.getLogger(__name__)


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

    Returns None (distinct from '') if OCR itself raised - a broken native
    dependency or corrupt image, not just an image with no text on it - so callers
    can tell "OCR failed" apart from "OCR ran and found nothing". Engine
    *construction* failures (e.g. a missing native library) are not caught here:
    they propagate so the caller/job fails loudly instead of returning empty
    results for every item.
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
