"""
=========================================================
ProcedureVQA
Visualization Utilities
=========================================================
Helper functions to crop, display, and zoom on highlighted steps.
=========================================================
"""

import cv2
import os

def crop_step_region(image_path, box, output_crop_path="output/step_crop.png"):
    """
    Crops the specific step region with padding to create a zoomed/magnified display.
    """
    image = cv2.imread(image_path)
    if image is None:
        return None

    h_img, w_img = image.shape[:2]

    # Parse box coordinates
    if isinstance(box, list) and len(box) == 4 and isinstance(box[0], list):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))
    elif isinstance(box, list) and len(box) == 4:
        x, y, w, h = box
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)
    else:
        return None

    # Apply 20px padding for context
    padding = 20
    x1_pad = max(0, x1 - padding)
    y1_pad = max(0, y1 - padding)
    x2_pad = min(w_img, x2 + padding)
    y2_pad = min(h_img, y2 + padding)

    crop = image[y1_pad:y2_pad, x1_pad:x2_pad]
    
    # Save the crop
    os.makedirs(os.path.dirname(output_crop_path), exist_ok=True)
    cv2.imwrite(output_crop_path, crop)
    return output_crop_path
