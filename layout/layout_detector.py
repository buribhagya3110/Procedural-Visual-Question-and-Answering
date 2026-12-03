"""
=========================================================
ProcedureVQA
Layout Detector
---------------------------------------------------------
Detects individual regions (step boxes) in a poster.
=========================================================
"""

import cv2
import os


class LayoutDetector:

    def __init__(self):
        print("✓ Layout Detector Ready")

    def detect_regions(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(image_path)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Blur
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Binary threshold
        thresh = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )[1]

        # Dilate to connect nearby text
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (15, 15)
        )

        thresh = cv2.dilate(
            thresh,
            kernel,
            iterations=2
        )

        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []

        for c in contours:

            x, y, w, h = cv2.boundingRect(c)

            if w < 80 or h < 40:
                continue

            regions.append((x, y, w, h))

        # Sort top-to-bottom then left-to-right
        regions = sorted(regions, key=lambda r: (r[1], r[0]))

        return image, regions

    def save_debug(self, image, regions):

        debug = image.copy()

        for i, (x, y, w, h) in enumerate(regions):

            cv2.rectangle(
                debug,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                debug,
                str(i + 1),
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        os.makedirs("output/debug", exist_ok=True)

        cv2.imwrite(
            "output/debug/layout_detection.jpg",
            debug
        )

        print("Saved: output/debug/layout_detection.jpg")


if __name__ == "__main__":

    detector = LayoutDetector()

    image, regions = detector.detect_regions(
        "data/posters/bus saftey.jpeg"
    )

    detector.save_debug(image, regions)

    print("Regions detected:", len(regions))