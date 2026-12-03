"""
=========================================================
ProcedureVQA
Arrow Detector Module
=========================================================
Detects arrows in procedural poster images using contour analysis.
=========================================================
"""

import cv2
import numpy as np

class ArrowDetector:
    def __init__(self):
        pass

    def detect_arrows(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Dilate to connect edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=1)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        arrows = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter contours by size
            if area < 400 or area > 60000:
                continue

            # Polygon approximation
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
            
            # Heuristic: arrows tend to have 5 to 9 vertices in basic CV representation
            if len(approx) in [5, 7, 8, 9]:
                x, y, w, h = cv2.boundingRect(cnt)
                # Ensure it's not a square or regular rectangle
                aspect_ratio = float(w) / h
                if 0.2 < aspect_ratio < 5.0:
                    arrows.append({
                        "box": [x, y, w, h],
                        "vertices": len(approx),
                        "aspect_ratio": aspect_ratio,
                        "area": float(area)
                    })

        return arrows
