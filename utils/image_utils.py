"""
=========================================================
Image Processing Module
=========================================================
Loads, validates, preprocesses and saves poster images.
Compatible with OCR pipeline.
=========================================================
"""

import cv2
import os
import numpy as np

SUPPORTED_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
]


def print_line():
    print("=" * 60)


def load_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found : {image_path}")

    image = cv2.imread(image_path)

    if image is None:
        raise Exception("Unable to load image.")

    return image


def validate_image(image_path):

    ext = os.path.splitext(image_path)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise Exception(
            f"Unsupported image format : {ext}"
        )

    return True


def resize_image(image,
                 width=1200):

    h, w = image.shape[:2]

    if w <= width:
        return image

    ratio = width / w

    new_height = int(h * ratio)

    resized = cv2.resize(
        image,
        (width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized


def remove_noise(image):

    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        10,
        10,
        7,
        21
    )


def enhance_contrast(image):

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    merged = cv2.merge((l, a, b))

    final = cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2BGR
    )

    return final


def sharpen(image):

    kernel = np.array([
        [-1, -1, -1],
        [-1, 9, -1],
        [-1, -1, -1]
    ])

    return cv2.filter2D(
        image,
        -1,
        kernel
    )


def preprocess_image(image_path):

    validate_image(image_path)

    print_line()
    print("Loading Image...")
    print_line()

    image = load_image(image_path)

    print("✓ Loaded")

    print()

    print("Original Size")

    print(image.shape)

    image = resize_image(image)

    print()

    print("✓ Resized")

    image = remove_noise(image)

    print("✓ Noise Removed")

    image = enhance_contrast(image)

    print("✓ Contrast Enhanced")

    image = sharpen(image)

    print("✓ Sharpened")

    return image


def save_image(image,
               output_path):

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    cv2.imwrite(
        output_path,
        image
    )

    print()

    print("Saved To")

    print(output_path)

    print()


if __name__ == "__main__":

    print_line()

    print("IMAGE PREPROCESSING")

    print_line()

    path = input("\nEnter Poster Path : ")

    image = preprocess_image(path)

    output = "output/preprocessed.jpg"

    save_image(image, output)

    print_line()

    print("Finished Successfully")

    print_line()