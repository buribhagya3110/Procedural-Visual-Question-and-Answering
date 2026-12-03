"""
=========================================================
ProcedureVQA
Rule Engine
---------------------------------------------------------
Routes user questions to the appropriate module.
=========================================================
"""

import os
import sys

# ---------------------------------------------------------
# Add Project Root
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------

from reasoning.question_classifier import QuestionClassifier
from reasoning.procedural_reasoning import ProceduralReasoner
from reasoning.semantic_search import SemanticSearch
from models.qwen_vl import get_qwen_vl
from PIL import Image


class RuleEngine:

    def __init__(self, knowledge_target="output/knowledge/knowledge.json"):

        print("\nLoading Rule Engine with Qwen3-VL & Procedural Flow...")

        self.knowledge_target = knowledge_target

        # Question Classifier
        self.classifier = QuestionClassifier()

        # Procedural Reasoner (runs on in-memory procedure)
        self.reasoner = ProceduralReasoner()

        # Semantic Search
        self.semantic = SemanticSearch()

        # Vision-Language Model (Qwen3-VL-4B-Instruct with BLIP fallback)
        self.vl_model = get_qwen_vl()

        self.reload_knowledge(self.knowledge_target)

        print(f"\n✓ Rule Engine Loaded Successfully (Vision backend: {self.vl_model.backend})")

    def reload_knowledge(self, knowledge_target=None):
        if knowledge_target is not None:
            self.knowledge_target = knowledge_target
        self.reasoner.load_knowledge(self.knowledge_target)
        self.semantic.load_knowledge(self.knowledge_target)

    # -----------------------------------------------------

    def route(self, image_path, question):

        question = question.strip()

        if question == "":
            return {
                "module": "None",
                "answer": "Please enter a question."
            }

        # -----------------------------
        # Question Classification
        # -----------------------------

        classified = self.classifier.classify(question)

        category = classified["category"]

        print("\nDetected Category :", category)

        # -----------------------------
        # Procedural Reasoning
        # -----------------------------

        if category in [
            "STEP",
            "NEXT",
            "PREVIOUS",
            "COUNT",
            "TITLE",
            "WARNING",
            "NOTE",
            "SEQUENCE",
            "FIRST",
            "LAST"
        ]:
            answer, matched_step = self.reasoner.answer_with_meta(classified)

            return {
                "module": "Procedural Flow & Next Step Engine",
                "answer": answer,
                "step_number": matched_step if matched_step is not None else classified.get("step_number"),
                "confidence": 0.98
            }

        # -----------------------------
        # Semantic Search
        # -----------------------------

        semantic_result = self.semantic.search(question)

        if semantic_result:

            confidence = semantic_result.get(
                "confidence",
                0
            )

            if confidence >= 0.65:

                return {

                    "module": "Semantic Search",

                    "answer": semantic_result["action"],

                    "confidence": confidence

                }

        # -----------------------------
        # Qwen3-VL Visual QA
        # -----------------------------

        if not os.path.exists(image_path):

            return {

                "module": "Qwen3-VL",

                "answer": f"Image not found:\n{image_path}"

            }

        try:
            pil_image = Image.open(image_path).convert("RGB")
            answer = self.vl_model.answer_question(
                pil_image,
                question
            )
        except Exception as e:
            answer = f"Visual reasoning error: {e}"

        backend_name = "Qwen3-VL" if self.vl_model.backend == "qwen3vl" else f"Qwen3-VL (Fallback: {self.vl_model.backend.upper()})"

        return {

            "module": backend_name,

            "answer": answer

        }


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    IMAGE_FOLDER = "data/posters"

    if not os.path.exists(IMAGE_FOLDER):

        print(f"\nFolder not found:\n{IMAGE_FOLDER}")

        sys.exit()

    images = sorted([

        img

        for img in os.listdir(IMAGE_FOLDER)

        if img.lower().endswith((".jpg", ".jpeg", ".png"))

    ])

    engine = RuleEngine()

    print("\n" + "=" * 70)
    print("          PROCEDURE VQA RULE ENGINE")
    print("=" * 70)

    while True:

        print("\nAvailable Posters\n")

        for i, img in enumerate(images, start=1):

            print(f"{i:2d}. {img}")

        print()

        choice = input(

            "Select Poster Number (or type 'exit') : "

        ).strip()

        if choice.lower() == "exit":

            print("\nExiting Rule Engine...")

            break

        if not choice.isdigit():

            print("\nPlease enter a valid number.")

            continue

        choice = int(choice)

        if choice < 1 or choice > len(images):

            print("\nInvalid poster number.")

            continue

        image_path = os.path.join(

            IMAGE_FOLDER,

            images[choice - 1]

        )

        print("\nSelected Poster :", images[choice - 1])

        while True:

            question = input(

                "\nAsk Question ('back' to change poster / 'exit' to quit): "

            ).strip()

            if question.lower() == "exit":

                print("\nExiting Rule Engine...")

                sys.exit()

            if question.lower() == "back":

                break

            try:

                result = engine.route(

                    image_path,

                    question

                )

                print("\n" + "=" * 70)

                print("Poster           :", images[choice - 1])

                print("Selected Module  :", result["module"])

                print("Answer           :", result["answer"])

                if "confidence" in result:

                    print(

                        "Confidence       :",

                        round(result["confidence"], 3)

                    )

                print("=" * 70)

            except Exception as e:

                print("\nError:")

                print(e)