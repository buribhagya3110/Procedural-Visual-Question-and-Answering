"""
OCR Extraction Module
---------------------
Uses PaddleOCR to extract text segments from a procedural
poster image along with confidence scores and bounding boxes.
This module normalizes OCR output for downstream layout and
knowledge extraction.
"""

import os
import json

import shutil

try:
    import pytesseract
    from PIL import Image
    _HAS_TESSERACT = True
    if os.path.exists("/opt/homebrew/bin/tesseract"):
        pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"
    elif shutil.which("tesseract"):
        pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
    _OCR_FRAMEWORK = "tesseract"
except ImportError:
    _HAS_TESSERACT = False
    _OCR_FRAMEWORK = None

try:
    from paddleocr import PaddleOCR
    if not _HAS_TESSERACT:
        _OCR_FRAMEWORK = "paddleocr"
except ImportError:
    pass

_OCR_MODEL = None


def _get_ocr_model(lang="en"):
    global _OCR_MODEL
    if _OCR_MODEL is None:
        if _OCR_FRAMEWORK == "paddleocr":
            try:
                _OCR_MODEL = PaddleOCR(use_angle_cls=True, lang=lang)
            except Exception as e:
                print(f"[OCR] PaddleOCR init failed ({e}), falling back to tesseract.")
                _OCR_MODEL = False
        elif _HAS_TESSERACT:
            _OCR_MODEL = None
        else:
            raise ImportError(
                "No OCR backend available. Install paddleocr or pytesseract."
            )
    return _OCR_MODEL


def _extract_text_with_tesseract(image_path):
    image = Image.open(image_path)
    ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT, lang="eng")

    parsed = []
    for i in range(len(ocr_data.get("text", []))):
        text = str(ocr_data["text"][i]).strip()
        if not text:
            continue

        confidence = 0.0
        conf_value = ocr_data.get("conf", [None] * len(ocr_data.get("text", [])))[i]
        try:
            confidence = float(conf_value) if conf_value not in [None, "", "-1"] else 0.0
        except (ValueError, TypeError):
            confidence = 0.0

        x = float(ocr_data.get("left", [0] * len(ocr_data.get("text", [])))[i])
        y = float(ocr_data.get("top", [0] * len(ocr_data.get("text", [])))[i])
        w = float(ocr_data.get("width", [0] * len(ocr_data.get("text", [])))[i])
        h = float(ocr_data.get("height", [0] * len(ocr_data.get("text", [])))[i])
        box = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        x1, y1, x2, y2, width, height, cx, cy = _compute_box_geometry(box)

        parsed.append({
            "text": text,
            "confidence": confidence,
            "box": box,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": width,
            "height": height,
            "x_center": cx,
            "y_center": cy,
        })

    return parsed


def _normalize_box(box):
    return [[float(point[0]), float(point[1])] for point in box]


def _compute_box_geometry(box):
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    x1 = min(xs)
    x2 = max(xs)
    y1 = min(ys)
    y2 = max(ys)
    width = x2 - x1
    height = y2 - y1
    cx = x1 + width / 2
    cy = y1 + height / 2
    return x1, y1, x2, y2, width, height, cx, cy


def extract_text(image_path):
    """Extract OCR segments from an image using PaddleOCR.

    Args:
        image_path (str): Path to a poster file.

    Returns:
        list[dict]: List of OCR blocks with text, confidence, box, and geometry.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if _OCR_FRAMEWORK == "paddleocr":
        ocr = _get_ocr_model()
        if ocr:
            try:
                results = ocr.ocr(image_path, cls=True)
                parsed = []
                for item in results:
                    box, rec_result = item[0], item[1]
                    text = rec_result[0] if isinstance(rec_result, (list, tuple)) else str(rec_result)
                    confidence = float(rec_result[1]) if isinstance(rec_result, (list, tuple)) else 0.0
                    text = text.strip()

                    if text == "":
                        continue

                    normalized_box = _normalize_box(box)
                    x1, y1, x2, y2, width, height, cx, cy = _compute_box_geometry(normalized_box)

                    parsed.append({
                        "text": text,
                        "confidence": confidence,
                        "box": normalized_box,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "width": width,
                        "height": height,
                        "x_center": cx,
                        "y_center": cy,
                    })

                return parsed
            except Exception as e:
                print(f"[OCR] PaddleOCR execution failed ({e}), falling back to tesseract.")

    if _HAS_TESSERACT:
        return _extract_text_with_tesseract(image_path)

    return []


def save_text(parsed, output_path="output/ocr_text.txt"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for item in parsed:
            handle.write(item["text"] + "\n")


def save_json(parsed, output_path="output/ocr_result.json"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(parsed, handle, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    image_path = input("Poster Path: ").strip()
    parsed = extract_text(image_path)
    if not parsed:
        print("No text detected by PaddleOCR.")
        raise SystemExit(1)

    save_text(parsed)
    save_json(parsed)

    print("\nOCR extraction complete.")
    print(f"Saved text to output/ocr_text.txt")
    print(f"Saved JSON to output/ocr_result.json")
