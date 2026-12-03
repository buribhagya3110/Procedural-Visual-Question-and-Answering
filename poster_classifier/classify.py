"""
Poster Classifier
-----------------
Classifies the poster based on title text so saved knowledge graphs
can use friendly names and organized JSON filenames.
"""

import re


class PosterClassifier:
    def __init__(self):
        self.patterns = {
            "helmet": ["helmet"],
            "bus": ["bus"],
            "railway": ["railway", "train"],
            "seatbelt": ["seat belt", "seatbelt"],
            "traffic_signal": ["traffic signal", "traffic awareness", "signal"],
            "pedestrian": ["pedestrian", "crossing"],
            "road_accident": ["road accident", "emergency"],
            "tb": ["tb", "tuberculosis"],
            "pulse_polio": ["pulse polio", "vaccination"],
            "organ_donation": ["organ donation"],
            "food_safety": ["food safety", "cooking", "recipe", "kitchen"],
            "health": ["health", "medical", "first aid", "hygiene"],
            "safety": ["safety", "danger", "warning", "caution"],
        }

    def classify(self, title):
        if not title:
            return "unknown"

        normalized = title.lower()
        for label, keywords in self.patterns.items():
            for keyword in keywords:
                if keyword in normalized:
                    return label

        return "unknown"


if __name__ == "__main__":
    classifier = PosterClassifier()
    examples = [
        "Railway Safety Rules",
        "Hand Washing Procedure",
        "Helmet Use Instructions",
        "How to Vaccinate Your Child",
    ]
    for example in examples:
        print(example, "->", classifier.classify(example))
