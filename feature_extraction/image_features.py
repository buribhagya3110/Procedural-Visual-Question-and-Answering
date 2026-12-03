"""
=========================================================
ProcedureVQA
Image Features Wrapper
=========================================================
Combines visual features (shapes, colors, flow) and arrow detection.
=========================================================
"""

from feature_extraction.visual_features import VisualFeatureExtractor
from feature_extraction.arrow_detector import ArrowDetector

class ImageFeatureExtractor:
    def __init__(self):
        self.visual_extractor = VisualFeatureExtractor()
        self.arrow_detector = ArrowDetector()

    def extract(self, image_path, ocr_boxes):
        # Extract general visual features
        features = self.visual_extractor.extract_features(image_path, ocr_boxes)
        
        # Detect arrows
        try:
            arrows = self.arrow_detector.detect_arrows(image_path)
            features["detected_arrows"] = arrows
            features["arrow_count"] = len(arrows)
        except Exception as e:
            print(f"Error detecting arrows: {e}")
            features["detected_arrows"] = []
            features["arrow_count"] = 0
            
        return features
