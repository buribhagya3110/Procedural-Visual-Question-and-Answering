"""
=========================================================
ProcedureVQA
Image Preprocessor
---------------------------------------------------------
Improves poster quality before OCR.
=========================================================
"""

import cv2


class ImagePreprocessor:

    def __init__(self):

        print("✓ Image Preprocessor Ready")

    # --------------------------------------------------

    def preprocess(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(image_path)

        # Resize large posters

        h, w = image.shape[:2]

        if w > 1400:

            scale = 1400 / w

            image = cv2.resize(

                image,

                None,

                fx=scale,

                fy=scale,

                interpolation=cv2.INTER_AREA

            )

        # Convert to Gray

        gray = cv2.cvtColor(

            image,

            cv2.COLOR_BGR2GRAY

        )

        # Remove Noise

        gray = cv2.GaussianBlur(

            gray,

            (3,3),

            0

        )

        # Adaptive Threshold

        thresh = cv2.adaptiveThreshold(

            gray,

            255,

            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

            cv2.THRESH_BINARY,

            31,

            11

        )

        return image, thresh


if __name__ == "__main__":

    processor = ImagePreprocessor()

    image, processed = processor.preprocess(
        "data/posters/hand wash.jpeg"
    )

    cv2.imwrite(
        "output/preprocessed_handwash.png",
        processed
    )

    print("\n✓ Saved to output/preprocessed_handwash.png")