"""
=========================================================
ProcedureVQA
BLIP Vision Question Answering
---------------------------------------------------------
Answers ONLY visual questions from procedural posters.
Procedural questions should be handled by the
Procedural Reasoning Engine.
=========================================================
"""

import os

try:
    import torch
    from transformers import BlipProcessor, BlipForQuestionAnswering
    _BLIP_AVAILABLE = True
except ImportError:
    _BLIP_AVAILABLE = False

from PIL import Image


class BLIPVQA:
    def __init__(self):
        self.available = _BLIP_AVAILABLE
        if not self.available:
            print("\nBLIP VQA unavailable: transformers or torch are not installed.")
            return

        print("\nLoading BLIP Model...")
        try:
            self.processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base", local_files_only=True)
            self.model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base", local_files_only=True)
        except Exception:
            self.processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
            self.model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print("✓ BLIP Loaded Successfully")

    def is_procedural_question(self, question):
        question = str(question).lower()
        procedural_keywords = [
            "which step comes after what",
            "next step",
            "previous step",
            "what comes after",
            "what comes before",
            "how many steps",
            "total steps",
            "sequence of steps",
        ]
        return any(keyword in question for keyword in procedural_keywords)

    def answer(self, image_path, question):
        if not self.available:
            return (
                "Visual question answering is currently unavailable because BLIP dependencies "
                "are not installed."
            )

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found:\n{image_path}")

        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, question, return_tensors="pt").to(self.device)

        output = self.model.generate(
            **inputs,
            max_new_tokens=15,
            num_beams=5,
            early_stopping=True,
        )
        answer = self.processor.decode(output[0], skip_special_tokens=True)
        return answer


_blip_instance = None


def ask_blip(image_path, question):
    global _blip_instance
    if _blip_instance is None:
        _blip_instance = BLIPVQA()
    return _blip_instance.answer(image_path, question)


if __name__ == "__main__":
    IMAGE_FOLDER = "data/posters"
    if not os.path.exists(IMAGE_FOLDER):
        print(f"Folder not found: {IMAGE_FOLDER}")
        exit(1)

    model = BLIPVQA()
    images = sorted([
        img
        for img in os.listdir(IMAGE_FOLDER)
        if img.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ])

    while True:
        print("\n" + "=" * 60)
        print("AVAILABLE POSTERS")
        print("=" * 60)
        for i, img in enumerate(images, start=1):
            print(f"{i:2d}. {img}")
        print("=" * 60)

        choice = input("\nSelect Poster Number (or type 'exit'): ").strip()
        if choice.lower() == "exit":
            print("\nExiting BLIP...")
            break
        if not choice.isdigit():
            print("\nPlease enter a valid number.")
            continue

        choice = int(choice)
        if choice < 1 or choice > len(images):
            print("\nInvalid poster number.")
            continue

        image_path = os.path.join(IMAGE_FOLDER, images[choice - 1])
        question = input("\nQuestion : ").strip()
        if not question:
            print("Question cannot be empty.")
            continue

        try:
            answer = model.answer(image_path, question)
            print("\n" + "=" * 60)
            print("Poster      :", images[choice - 1])
            print("Question    :", question)
            print("BLIP Answer :")
            print(answer)
            print("=" * 60)
        except Exception as e:
            print("\nError:")
            print(e)
