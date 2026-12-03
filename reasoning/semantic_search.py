"""
=========================================================
ProcedureVQA
Semantic Search
---------------------------------------------------------
Uses Sentence Transformers to find the most relevant
procedure step from the Knowledge Graph.
=========================================================
"""

import json
import os

try:
    from sentence_transformers.util import cos_sim
    from models.embedding_model import get_embedding_model
    _SEMANTIC_AVAILABLE = True
except ImportError:
    cos_sim = None
    get_embedding_model = None
    _SEMANTIC_AVAILABLE = False


class SemanticSearch:

    def __init__(self):
        self.available = _SEMANTIC_AVAILABLE
        self.knowledge = {}
        self.embeddings = []
        self.steps = []

        if not self.available:
            print("\nSemantic Search disabled: sentence_transformers is not installed.")
            return

        print("\nLoading Semantic Search Model...")
        self.model = get_embedding_model()
        print("✓ Semantic Search Ready")

    # -------------------------------------------------

    def load_knowledge(
        self,
        target="output/knowledge/knowledge.json"
    ):
        if not self.available:
            self.steps = []
            self.embeddings = []
            self.knowledge = {}
            return

        if hasattr(target, "to_dict"):
            self.knowledge = target.to_dict()
        elif isinstance(target, dict):
            self.knowledge = target
        else:
            if not os.path.exists(target):
                raise FileNotFoundError(target)
            with open(target, "r", encoding="utf-8") as f:
                self.knowledge = json.load(f)

        self.build_embeddings()

    # -------------------------------------------------

    def build_embeddings(self):
        self.steps = []
        texts = []

        for step_no, step in self.knowledge.get("steps", {}).items():
            self.steps.append(step)
            texts.append(step.get("action", ""))

        if not texts:
            self.embeddings = []
            return

        self.embeddings = self.model.encode(
            texts,
            convert_to_tensor=True
        )

        print()
        print("Semantic Embeddings Built")
        print("Total Steps :", len(self.steps))

    # -------------------------------------------------

    def search(self, question):
        if not self.available or not self.steps:
            return None

        query_embedding = self.model.encode(
            question,
            convert_to_tensor=True
        )

        similarities = cos_sim(
            query_embedding,
            self.embeddings
        )[0]

        best_index = similarities.argmax().item()
        confidence = similarities[best_index].item()
        step = self.steps[best_index]

        return {
            "step_number": step.get("step_number"),
            "action": step.get("action"),
            "confidence": confidence
        }


# =========================================================

if __name__ == "__main__":

    semantic = SemanticSearch()

    semantic.load_knowledge()

    while True:

        question = input("\nQuestion : ")

        if question.lower() == "exit":
            break

        result = semantic.search(question)

        print()

        print("=" * 60)

        print("Step :", result["step_number"])

        print("Action :", result["action"])

        print("Confidence :", round(result["confidence"], 3))

        print("=" * 60)