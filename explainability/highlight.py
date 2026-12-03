"""
=========================================================
ProcedureVQA
Step Highlighting Module
=========================================================
Visually highlights the bounding box of a specific step
on the poster image with translucent overlays and labels.
=========================================================
"""

import cv2
import numpy as np
import os

class StepHighlighter:
    def __init__(self):
        pass

    def highlight(self, image_path, box, step_number, output_path="output/highlighted.png"):
        """
        Highlights a step on the poster image.
        
        Args:
            image_path (str): Path to input image.
            box (list): Bounding box in format [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] or [x, y, w, h].
            step_number (int/str): The step number to label.
            output_path (str): Path to save highlighted output.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        h_img, w_img = image.shape[:2]

        # Parse box coordinates
        if isinstance(box, list) and len(box) == 4 and isinstance(box[0], list):
            # Polygon box (list of 4 points)
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x1, y1 = int(min(xs)), int(min(ys))
            x2, y2 = int(max(xs)), int(max(ys))
        elif isinstance(box, list) and len(box) == 4:
            # [x, y, w, h] box
            x, y, w, h = box
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
        else:
            raise ValueError(f"Unsupported box format: {box}")

        # Clip coordinates to image boundary
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        # Create overlay copy for translucent fill
        overlay = image.copy()
        
        # Draw translucent filled rectangle (premium blue-green color)
        highlight_color = (255, 165, 0) # Orange-ish BGR (blue highlight in BGR)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), highlight_color, -1)
        
        # Blend the overlay
        alpha = 0.25
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

        # Draw a solid border around the box
        cv2.rectangle(image, (x1, y1), (x2, y2), highlight_color, 3)

        # Add a premium badge above or inside the highlighted box
        label_text = f"Step {step_number}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.5, min(1.2, (x2 - x1) / 150))
        thickness = max(1, int(font_scale * 2))
        
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        
        # Position the label background box (badge)
        badge_y1 = max(0, y1 - text_h - 10)
        badge_y2 = y1
        badge_x1 = x1
        badge_x2 = x1 + text_w + 10
        
        if badge_y1 == 0:  # If too close to the top edge, put inside the box
            badge_y1 = y1
            badge_y2 = y1 + text_h + 10
            
        cv2.rectangle(image, (badge_x1, badge_y1), (badge_x2, badge_y2), highlight_color, -1)
        
        # Draw white label text on the badge
        cv2.putText(
            image, 
            label_text, 
            (badge_x1 + 5, badge_y2 - 5 if badge_y1 < y1 else badge_y2 - baseline - 5), 
            font, 
            font_scale, 
            (255, 255, 255), 
            thickness, 
            cv2.LINE_AA
        )

        # Save output image
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, image)
        return output_path
