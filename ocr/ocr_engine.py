"""
=========================================================
ProcedureVQA
OCR Engine
---------------------------------------------------------
Extracts ordered text from procedural posters.
=========================================================
"""

import cv2
import pytesseract
import numpy as np

from PIL import Image


class OCREngine:

    def __init__(self):

        print("\nLoading OCR Engine...")

        print("✓ OCR Ready")

    # -----------------------------------------------------

    def preprocess(self, image):

        gray = cv2.cvtColor(

            image,

            cv2.COLOR_BGR2GRAY

        )

        gray = cv2.GaussianBlur(

            gray,

            (3, 3),

            0

        )

        thresh = cv2.threshold(

            gray,

            0,

            255,

            cv2.THRESH_BINARY + cv2.THRESH_OTSU

        )[1]

        return thresh

    # -----------------------------------------------------

    def extract(self, image_path):

        image = cv2.imread(image_path)

        if image is None:

            raise FileNotFoundError(image_path)

        processed = self.preprocess(image)

        data = pytesseract.image_to_data(

            processed,

            output_type=pytesseract.Output.DICT

        )

        lines = []

        n = len(data["text"])

        for i in range(n):

            text = data["text"][i].strip()

            if text == "":
                continue

            confidence = float(data["conf"][i])

            if confidence < 40:
                continue

            lines.append({

                "text": text,

                "left": data["left"][i],

                "top": data["top"][i],

                "width": data["width"][i],

                "height": data["height"][i],

                "confidence": confidence

            })

        return self.merge_lines(lines)

    # -----------------------------------------------------

    def merge_lines(self, words):

        if len(words) == 0:
            return []

        words = sorted(

            words,

            key=lambda x: (

                x["top"],

                x["left"]

            )

        )

        merged = []

        current = [words[0]]

        tolerance = 15

        for word in words[1:]:

            if abs(

                word["top"]

                -

                current[-1]["top"]

            ) < tolerance:

                current.append(word)

            else:

                merged.append(current)

                current = [word]

        merged.append(current)

        results = []

        for line in merged:

            line = sorted(

                line,

                key=lambda x: x["left"]

            )

            sentence = " ".join(

                x["text"]

                for x in line

            )

            results.append(sentence)

        return results


# =========================================================

if __name__ == "__main__":

    OCR = OCREngine()

    image = input("\nPoster Path : ")

    lines = OCR.extract(image)

    print()

    print("=" * 60)

    print("OCR OUTPUT")

    print("=" * 60)

    for i, line in enumerate(lines, start=1):

        print(i, ":", line)

    print("=" * 60)