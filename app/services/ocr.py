from paddleocr import PaddleOCR

try:
    import paddlex.utils.download as _paddlex_download

    _paddlex_download.print = lambda *args, **kwargs: None
    _paddlex_download._ProgressPrinter.print = lambda self, *args, **kwargs: None
except ImportError:
    pass

_ocr = PaddleOCR(lang="en", use_textline_orientation=True, enable_mkldnn=False)


def extract_text_from_image(image) -> str:
    """Run PaddleOCR against an image path, URL, or numpy array and return the
    recognized text joined into a single string. Returns '' on any OCR failure.
    """
    try:
        results = _ocr.predict(image)
        texts = []
        for result in results:
            texts.extend(result["rec_texts"])
        return " ".join(texts)
    except Exception:
        return ""
