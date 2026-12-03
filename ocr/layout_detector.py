"""
=========================================================
ProcedureVQA
Layout Detector
---------------------------------------------------------
Detects individual procedure blocks from a poster.
=========================================================
"""

import cv2
import os


class LayoutDetector:

    def __init__(self):

        print("✓ Layout Detector Ready")

    # --------------------------------------------------

    def detect(self, image_path, output_folder="output/crops"):

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(image_path)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        thresh = cv2.adaptiveThreshold(

            blur,

            255,

            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

            cv2.THRESH_BINARY_INV,

            31,

            15

        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (5, 5)
        )

        morph = cv2.dilate(
            thresh,
            kernel,
            iterations=2
        )

        contours, _ = cv2.findContours(

            morph,

            cv2.RETR_EXTERNAL,

            cv2.CHAIN_APPROX_SIMPLE

        )

        os.makedirs(output_folder, exist_ok=True)

        crops = []

        index = 1

        for cnt in contours:

            x, y, w, h = cv2.boundingRect(cnt)

            area = w * h

            if area < 25000:
                continue

            crop = image[y:y+h, x:x+w]

            filename = os.path.join(

                output_folder,

                f"step_{index}.png"

            )

            cv2.imwrite(filename, crop)

            crops.append((x, y, filename))

            index += 1

        crops = sorted(crops, key=lambda c: (c[1], c[0]))

        print()

        print("Detected Blocks :", len(crops))

        for i, (_, _, file) in enumerate(crops, start=1):

            print(f"{i}. {file}")

        return crops


# =========================================================

if __name__ == "__main__":

    detector = LayoutDetector()

    detector.detect(
        "data/posters/hand wash.jpeg"
    )