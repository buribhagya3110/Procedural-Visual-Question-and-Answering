"""
Visual Feature Extraction Module
--------------------------------
Extracts visual information from procedural posters.

Features:
- Flow direction
- Arrows
- Shapes
- Dominant Colors
- Numbered Regions
"""

import cv2
import numpy as np


class VisualFeatureExtractor:

    def __init__(self):
        pass

    def detect_edges(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(
            gray,
            80,
            180
        )

        return edges

    def detect_contours(self, image):

        edges = self.detect_edges(image)

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        return contours

    def detect_shapes(self, image):

        contours = self.detect_contours(image)

        shapes = []

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area < 300:
                continue

            perimeter = cv2.arcLength(cnt, True)

            approx = cv2.approxPolyDP(
                cnt,
                0.02 * perimeter,
                True
            )

            vertices = len(approx)

            if vertices == 3:
                shape = "Triangle"

            elif vertices == 4:
                shape = "Rectangle"

            elif vertices > 6:
                shape = "Circle"

            else:
                shape = "Polygon"

            shapes.append(shape)

        return shapes

    def detect_flow_direction(self, ocr_boxes):

        if len(ocr_boxes) < 2:
            return "Unknown"

        xs = []
        ys = []

        for item in ocr_boxes:

            box = item["box"]

            x = np.mean([p[0] for p in box])
            y = np.mean([p[1] for p in box])

            xs.append(x)
            ys.append(y)

        x_spread = max(xs) - min(xs)
        y_spread = max(ys) - min(ys)

        if y_spread > x_spread:
            return "Top-Bottom"

        return "Left-Right"

    def dominant_color(self, image):

        pixels = image.reshape((-1, 3))

        pixels = np.float32(pixels)

        criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            20,
            0.2
        )

        K = 3

        _, labels, centers = cv2.kmeans(
            pixels,
            K,
            None,
            criteria,
            10,
            cv2.KMEANS_RANDOM_CENTERS
        )

        counts = np.bincount(labels.flatten())

        dominant = centers[np.argmax(counts)]

        return dominant.astype(int).tolist()

    def extract_features(self, image_path, ocr_boxes):

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(image_path)

        shapes = self.detect_shapes(image)

        flow = self.detect_flow_direction(ocr_boxes)

        color = self.dominant_color(image)

        return {

            "flow_direction": flow,

            "detected_shapes": shapes,

            "dominant_color": color,

            "num_regions": len(shapes)

        }


if __name__ == "__main__":

    from ocr.ocr_extract import extract_text_with_boxes

    image = input("Enter image path: ")

    ocr = extract_text_with_boxes(image)

    extractor = VisualFeatureExtractor()

    features = extractor.extract_features(
        image,
        ocr
    )

    print("\nVisual Features\n")

    for k, v in features.items():

        print(k, ":", v)