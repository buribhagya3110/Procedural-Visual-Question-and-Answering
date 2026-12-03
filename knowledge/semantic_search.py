"""
=========================================================
ProcedureVQA
AI Semantic Search Engine
---------------------------------------------------------
Uses Sentence Transformers to retrieve procedural steps
based on semantic similarity.
=========================================================
"""

import json
import os
import re

from sentence_transformers.util import cos_sim
from models.embedding_model import get_embedding_model


class SemanticSearch:

    # =====================================================
    # Constructor
    # =====================================================

    def __init__(self):

        print("\nLoading Semantic Search Model...")

        self.model = get_embedding_model()

        print("✓ Semantic Model Loaded")

        self.knowledge = {}

        self.embedding_cache = []

    # =====================================================
    # Load Knowledge Graph
    # =====================================================

    def load_knowledge(self, path="output/knowledge.json"):

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Knowledge file not found:\n{path}"
            )

        with open(path, "r", encoding="utf-8") as file:

            self.knowledge = json.load(file)

        required_keys = [
            "title",
            "steps",
            "warnings",
            "notes",
            "metadata"
        ]

        for key in required_keys:

            if key not in self.knowledge:

                raise ValueError(
                    f"Missing '{key}' in knowledge.json"
                )

        print("\n" + "=" * 60)
        print("KNOWLEDGE GRAPH LOADED")
        print("=" * 60)
        print("Title        :", self.knowledge["title"])
        print("Total Steps  :", len(self.knowledge["steps"]))
        print("Warnings     :", len(self.knowledge["warnings"]))
        print("Notes        :", len(self.knowledge["notes"]))
        print("=" * 60)

        self.build_embeddings()

    # =====================================================
    # Text Cleaning
    # =====================================================

    def preprocess(self, text):

        text = text.lower()

        text = re.sub(r"[^\w\s]", "", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # =====================================================
    # Build Embeddings
    # =====================================================

    def build_embeddings(self):

        print("\nBuilding Semantic Embeddings...")

        self.embedding_cache.clear()

        for step in self.knowledge["steps"].values():

            sentence = self.preprocess(

                step["action"]

            )

            embedding = self.model.encode(

                sentence,

                convert_to_tensor=True

            )

            self.embedding_cache.append(

                {

                    "step": step,

                    "embedding": embedding

                }

            )

        print(
            f"✓ Built {len(self.embedding_cache)} embeddings"
        )

    # =====================================================
    # Search
    # =====================================================

    def search(self, query):

        query = self.preprocess(query)

        query_embedding = self.model.encode(

            query,

            convert_to_tensor=True

        )

        best_step = None

        best_score = -1

        for item in self.embedding_cache:

            similarity = cos_sim(

                query_embedding,

                item["embedding"]

            ).item()

            if similarity > best_score:

                best_score = similarity

                best_step = item["step"]

        return best_step, best_score

    # =====================================================
    # Pretty Print
    # =====================================================

    def print_result(self, step, score):

        print("\n" + "=" * 60)

        print("BEST MATCH")

        print("=" * 60)

        print("Step Number :", step["step_number"])

        print("Action      :", step["action"])

        print("Confidence  :", round(score, 3))

        print("=" * 60)


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    engine = SemanticSearch()

    engine.load_knowledge()

    while True:

        question = input("\nAsk Question : ")

        if question.lower() == "exit":
            break

        step, score = engine.search(question)

        engine.print_result(step, score)