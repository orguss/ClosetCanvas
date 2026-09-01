import argparse
import json
import os
from io import BytesIO

import requests
from PIL import Image, ImageFilter, ImageOps

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - optional for minimal environments
    hf_hub_download = None

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional for minimal environments
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

try:
    from paddleocr import PaddleOCR
except Exception:  # pragma: no cover - optional dependency in lighter environments
    PaddleOCR = None

try:
    import easyocr
except Exception:  # pragma: no cover - optional dependency in lighter environments
    easyocr = None


def _get_paddle_ocr_reader():
    if PaddleOCR is None:
        return None

    try:
        return PaddleOCR(lang='en', use_textline_orientation=True)
    except Exception:  # pragma: no cover - optional runtime dependency when OCR backend is unavailable
        return None


def _get_easyocr_reader():
    if easyocr is None:
        return None

    try:
        return easyocr.Reader(['en'], gpu=False)
    except Exception:  # pragma: no cover - optional runtime dependency when OCR backend is unavailable
        return None


def download_dataset_file(repo_id: str, filename: str, token: str | None = None) -> str:
    if os.path.exists(filename):
        return filename

    if hf_hub_download is None:
        raise ImportError("huggingface_hub is required to download dataset files. Install project dependencies or keep the dataset file locally.")

    if not token:
        raise FileNotFoundError(f"Dataset file '{filename}' not found locally and no HF_TOKEN was provided.")

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type='dataset',
        token=token,
    )


def load_dataset_items(file_path: str, start: int = 0, limit: int | None = None):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        if 'items' in data and isinstance(data['items'], list):
            data = data['items']
        elif 'data' in data and isinstance(data['data'], list):
            data = data['data']
        else:
            raise ValueError('Expected a list of items or a dict containing an "items"/"data" list.')

    if not isinstance(data, list):
        raise ValueError(f'Expected a list of records, got {type(data).__name__}.')

    return data[start: start + limit] if limit is not None else data[start:]


def get_item_name(item):
    if not isinstance(item, dict):
        return ''

    for key in ('item_name', 'name', 'title', 'product_name', 'product_title'):
        value = item.get(key)
        if value:
            return str(value)
    return ''


def _pick_image_value(value):
    if not value:
        return None

    if isinstance(value, str):
        return value

    if isinstance(value, dict):
        for key in ('hi_res', 'high_res', 'large', 'large_url', 'image_url', 'url', 'src', 'source'):
            candidate = value.get(key)
            if candidate:
                return candidate if isinstance(candidate, str) else _pick_image_value(candidate)

    return None


def get_last_image_url(item):
    if not isinstance(item, dict):
        return None

    for key in ('image_url', 'large_image_url', 'high_res', 'hi_res', 'large', 'src', 'source', 'url'):
        candidate = _pick_image_value(item.get(key))
        if candidate:
            return candidate

    images = item.get('images') or item.get('image') or item.get('image_urls') or []
    if isinstance(images, str):
        return images
    if isinstance(images, dict):
        images = [images]
    if not isinstance(images, list):
        return None

    for image in reversed(images):
        candidate = _pick_image_value(image)
        if candidate:
            return candidate

    return None


def preprocess_image(image: Image.Image) -> Image.Image:
    image = image.resize((max(image.width * 3, 1), max(image.height * 3, 1)))
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    image = image.filter(ImageFilter.SHARPEN)
    return image


def _extract_from_paddle(image: Image.Image):
    paddle_ocr = _get_paddle_ocr_reader()
    if paddle_ocr is None:
        return ''

    try:
        buf = BytesIO()
        image.save(buf, format='PNG')
        result = paddle_ocr.ocr(buf.getvalue())
        if not result:
            return ''

        texts = []
        for line in result:
            for item in line:
                text = item[1][0] if isinstance(item, (list, tuple)) and len(item) > 1 and isinstance(item[1], (list, tuple)) else ''
                if text:
                    texts.append(str(text))
        return ' '.join(texts)
    except Exception:
        return ''


def _extract_from_easyocr(image: Image.Image):
    reader = _get_easyocr_reader()
    if reader is None:
        return ''

    try:
        result = reader.readtext(image, detail=0, paragraph=False)
        if not result:
            return ''
        return ' '.join(str(x) for x in result)
    except Exception:
        return ''


def extract_text_from_url(image_url):
    if not image_url:
        return ''

    try:
        response = requests.get(image_url, timeout=30)
        response.raise_for_status()
    except Exception:
        return ''

    try:
        img = Image.open(BytesIO(response.content)).convert('RGB')
        img = preprocess_image(img)

        text = _extract_from_paddle(img)
        if text.strip():
            return text

        return _extract_from_easyocr(img)
    except Exception:
        return ''


def process_batch(items, extractor=extract_text_from_url):
    results = []
    print(f'Processing {len(items)} items')

    for item in items:
        title = get_item_name(item)
        image_url = get_last_image_url(item)
        extracted_text = extractor(image_url) if callable(extractor) else extractor

        results.append({
            'item_name': title,
            'text_extracted': extracted_text,
            'image_url': image_url,
        })

    return results


def main():
    parser = argparse.ArgumentParser(description='OCR the last image in each dataset item in batches.')
    parser.add_argument('--limit', type=int, default=None, help='Process only the first N items after --start.')
    parser.add_argument('--batch-size', type=int, default=10, help='How many items to process per batch.')
    parser.add_argument('--start', type=int, default=0, help='Start index for processing.')
    parser.add_argument('--repo-id', default='orguss/cc_data', help='Hugging Face dataset repo id')
    parser.add_argument('--filename', default='cc_sample_data.json', help='Dataset file in the repo')
    parser.add_argument('--output', default='ocr_results.json', help='Where to save the final JSON output')
    parser.add_argument('--token', default=os.environ.get('HF_TOKEN'), help='Optional HF token')
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError('--batch-size must be greater than 0')
    if args.start < 0:
        raise ValueError('--start must be >= 0')
    if args.limit is not None and args.limit <= 0:
        raise ValueError('--limit must be greater than 0')

    dataset_file = download_dataset_file(args.repo_id, args.filename, args.token)
    items = load_dataset_items(dataset_file, start=args.start, limit=args.limit)
    all_results = []

    for batch_start in range(0, len(items), args.batch_size):
        batch = items[batch_start:batch_start + args.batch_size]
        all_results.extend(process_batch(batch))

    if not all_results:
        print('No items matched the current filters.')
        return

    for row in all_results[:5]:
        print('ITEM:', row['item_name'])
        print('TEXT:', row['text_extracted'])
        print('-' * 80)

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f'Saved {len(all_results)} OCR results to {args.output}')


if __name__ == '__main__':
    main()
