import json
from io import BytesIO

import requests
from PIL import Image, ImageFilter, ImageOps

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None

try:
    from paddleocr import PaddleOCR
except Exception:  # pragma: no cover
    PaddleOCR = None


IMAGE_URL = "https://m.media-amazon.com/images/I/514DJc9xWhL._AC_UL1024_.jpg"
OUTPUT_PATH = "single_ocr_result.json"


def preprocess_image(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    image = image.resize((max(image.width * 2, 1), max(image.height * 2, 1)))
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    image = image.filter(ImageFilter.SHARPEN)
    return image


def extract_with_easyocr(image: Image.Image) -> str:
    if easyocr is None:
        return ""
    try:
        reader = easyocr.Reader(["en"], gpu=False)
        result = reader.readtext(image, detail=0, paragraph=False)
        return " ".join(str(x) for x in result if str(x).strip())
    except Exception:
        return ""


def extract_with_paddleocr(image: Image.Image) -> str:
    if PaddleOCR is None:
        return ""
    try:
        ocr = PaddleOCR(lang="en", use_textline_orientation=True)
        buf = BytesIO()
        image.save(buf, format="PNG")
        result = ocr.ocr(buf.getvalue())
        if not result:
            return ""

        texts = []
        for line in result:
            for item in line:
                text = item[1][0] if isinstance(item, (list, tuple)) and len(item) > 1 and isinstance(item[1], (list, tuple)) else ""
                if text:
                    texts.append(str(text))
        return " ".join(texts)
    except Exception:
        return ""


def run_ocr_for_url(image_url: str) -> dict:
    response = requests.get(image_url, timeout=60)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content))
    processed = preprocess_image(image)

    texts = {
        "easyocr": extract_with_easyocr(processed),
        "paddleocr": extract_with_paddleocr(processed),
    }

    best = texts["easyocr"] or texts["paddleocr"]
    payload = {
        "image_url": image_url,
        "ocr_text": best,
        "models": texts,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload


if __name__ == "__main__":
    result = run_ocr_for_url(IMAGE_URL)
    print(json.dumps(result, ensure_ascii=False, indent=2))
