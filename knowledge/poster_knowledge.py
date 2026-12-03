"""
Poster Knowledge Generator
--------------------------
Uses OCR and spatial parsing to build a procedural knowledge graph,
then saves the JSON file under output/knowledge.
"""

import os

from ocr.ocr_extract import extract_text
from layout.spatial_parser import SpatialParser
from knowledge.knowledge_builder import KnowledgeBuilder
from poster_classifier.classify import PosterClassifier


class PosterKnowledgeGenerator:
    def __init__(self):
        self.ocr_extractor = extract_text
        self.parser = SpatialParser()
        self.builder = KnowledgeBuilder()
        self.classifier = PosterClassifier()

    def process(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        ocr_blocks = self.ocr_extractor(image_path)
        if not ocr_blocks:
            raise ValueError("No OCR text detected for image.")

        title_candidates = [block["text"] for block in ocr_blocks if len(block["text"]) > 3]
        title = title_candidates[0] if title_candidates else os.path.splitext(os.path.basename(image_path))[0]

        steps = self.parser.parse(ocr_blocks)
        if not steps:
            raise ValueError("No procedural steps could be extracted from OCR output.")

        knowledge_graph = self.builder.build(title, steps)

        poster_type = self.classifier.classify(title)
        output_dir = os.path.join("output", "knowledge")
        os.makedirs(output_dir, exist_ok=True)
        poster_name = poster_type if poster_type != "unknown" else os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(output_dir, f"{poster_name}.json")
        self.builder.save(output_path)

        return {
            "image_path": image_path,
            "knowledge": knowledge_graph,
            "output_path": output_path,
            "poster_type": poster_type,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate procedural knowledge JSON from a poster image.")
    parser.add_argument("image_path", help="Path to the input poster image.")
    args = parser.parse_args()

    generator = PosterKnowledgeGenerator()
    result = generator.process(args.image_path)
    print(f"Knowledge graph saved to: {result['output_path']}")
