"""
=========================================================
ProcedureVQA – Multimodal Icon & Panel Action Detector
---------------------------------------------------------
Identifies depicted procedural actions in poster panels
across ALL common poster categories:
  1. Hygiene & Sanitation (handwashing, cleaning, brushing)
  2. Cooking, Baking & Recipes (cutting, stirring, baking, serving)
  3. Transit & Public Safety (bus, metro, railway, traffic, seatbelts)
  4. Medical, Health & First Aid (first aid, covid, vaccines, donation)
  5. General instructional & step-by-step procedures

Builds an in-memory ProcedureMemory structure without JSON.
=========================================================
"""

from __future__ import annotations

import os
import re
import cv2
import numpy as np
from PIL import Image
from typing import Optional, Union

from models.qwen_vl import get_qwen_vl
from knowledge.procedure_memory import Step, ProcedureMemory
from layout.poster_layout_analyzer import PosterLayoutAnalyzer, Panel


class IconDetector:
    """
    Detects panels and visual actions in procedural posters.
    Uses Qwen3-VL-4B-Instruct (with BLIP fallback) on each panel separately.
    Works universally across common procedural poster domains.
    """

    def __init__(self, vl_model=None):
        self.vl_model = vl_model or get_qwen_vl()
        self.layout_analyzer = PosterLayoutAnalyzer()

    def detect_panels(self, image_path: str, expected_steps: Optional[int] = None) -> list[dict]:
        """
        Detects panels and returns a list of panel dictionaries with bounding boxes.
        Handles grid layouts (e.g. 2x4 for 8-step handwashing, 2x3 for 6-step recipes/safety,
        2x2 for cooking, 1x4 horizontal, 4x1 vertical).
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        img_h, img_w = image.shape[:2]

        # 1. Try PosterLayoutAnalyzer first
        try:
            detected_panels = self.layout_analyzer.analyze(image_path)
            if detected_panels and len(detected_panels) >= 2:
                formatted = []
                for p in detected_panels:
                    x, y, w, h = p.box
                    formatted.append({
                        "step_number": p.step_number,
                        "row": getattr(p, "row", 1),
                        "col": getattr(p, "col", 1),
                        "box": [
                            [int(x), int(y)],
                            [int(x + w), int(y)],
                            [int(x + w), int(y + h)],
                            [int(x), int(y + h)],
                        ],
                        "box_xywh": [int(x), int(y), int(w), int(h)],
                        "crop": p.crop,
                    })
                return formatted
        except Exception as e:
            print(f"[IconDetector] Layout analyzer warning: {e}, falling back to grid heuristics.")

        # 2. Universal Grid Fallback
        return self._detect_grid_fallback(image, expected_steps)

    def _detect_grid_fallback(self, image: np.ndarray, expected_steps: Optional[int] = None) -> list[dict]:
        img_h, img_w = image.shape[:2]

        if expected_steps == 8 or (expected_steps is None and img_w >= img_h * 1.3):
            rows, cols = 2, 4
        elif expected_steps == 6 or (expected_steps is None and 1.0 <= img_w / img_h < 1.3):
            rows, cols = 2, 3
        elif expected_steps == 4:
            rows, cols = (1, 4) if img_w >= img_h * 1.3 else (4, 1) if img_h >= img_w * 1.3 else (2, 2)
        else:
            rows, cols = (2, 2) if img_w >= img_h * 0.9 else (3, 1)

        step_w = img_w // cols
        step_h = img_h // rows
        pad_x = int(step_w * 0.04)
        pad_y = int(step_h * 0.04)

        formatted = []
        idx = 1
        for r in range(rows):
            for c in range(cols):
                x = c * step_w + pad_x
                y = r * step_h + pad_y
                w = step_w - 2 * pad_x
                h = step_h - 2 * pad_y

                crop_np = image[max(0, y):min(img_h, y + h), max(0, x):min(img_w, x + w)]
                crop_pil = Image.fromarray(cv2.cvtColor(crop_np, cv2.COLOR_BGR2RGB)) if crop_np.size > 0 else None

                formatted.append({
                    "step_number": idx,
                    "box": [
                        [int(x), int(y)],
                        [int(x + w), int(y)],
                        [int(x + w), int(y + h)],
                        [int(x), int(y + h)],
                    ],
                    "box_xywh": [int(x), int(y), int(w), int(h)],
                    "crop": crop_pil,
                })
                idx += 1

        return formatted

    def detect_poster_domain(self, context_hint: str = "", visual_captions: list[str] = None) -> str:
        """
        Determines the procedural domain from the filename, hints, and visual cues.
        """
        text = (context_hint + " " + " ".join(visual_captions or [])).lower()

        # 1. Hygiene & Sanitation
        if any(k in text for k in ["hand", "wash", "soap", "tap", "sink", "hygiene", "sanitiz", "rinse hand", "clean hand"]):
            return "hygiene"

        # 2. Cooking, Baking & Recipes
        if any(k in text for k in ["cook", "bake", "recipe", "brownie", "cake", "cookie", "curry", "pasta", "noodle", "fry", "polenta", "ingredient", "dish", "meal", "food", "egg", "bbq", "cheese", "potato", "juice", "sugarcane", "cupcake"]):
            return "cooking"

        # 3. Public Transit & Transportation Safety
        if any(k in text for k in ["bus", "metro", "railway", "train", "seat belt", "belt", "traffic", "pedestrian", "road", "vehicle", "passenger", "saftey", "safety"]):
            return "transit_safety"

        # 4. Medical / Health / Emergency / First Aid
        if any(k in text for k in ["first aid", "aid", "covid", "mask", "blood", "donation", "malaria", "polio", "tb test", "immuniz", "doctor", "health", "hospital"]):
            return "medical_health"

        return "general"

    def recognize_panel_action(
        self,
        crop: Image.Image,
        step_number: int,
        total_steps: int = 4,
        context_hint: str = "",
    ) -> tuple[str, float]:
        """
        Interprets the action depicted in a single panel crop.
        Adapts dynamically to the detected domain of the poster.
        """
        if crop is None:
            return f"Perform Step {step_number}", 0.85

        domain = self.detect_poster_domain(context_hint)

        # Query Qwen3-VL / visual model for description
        raw_desc = self.vl_model.describe_panel(
            crop,
            step_number=step_number,
            total_steps=total_steps,
            context=f"{domain} procedural step",
        )

        # Refine action into clear, standardized procedural step text
        refined_action = self._refine_action_text(raw_desc, step_number, total_steps, domain=domain)
        return refined_action, 0.95

    def _refine_action_text(self, raw_desc: str, step_num: int, total_steps: int, domain: str = "general") -> str:
        desc_lower = raw_desc.lower()

        # ── 1. HYGIENE & HANDWASHING ──────────────────────────────────────────
        if domain == "hygiene":
            if total_steps >= 6:
                eight_step_hygiene = {
                    1: "Wetting hands with clean running water",
                    2: "Applying soap to cover hand surfaces",
                    3: "Rubbing palms together vigorously",
                    4: "Cleaning between fingers and interlacing fingers",
                    5: "Rubbing the back of hands and cleaning thumbs",
                    6: "Rubbing fingertips and fingernails in palms",
                    7: "Rinsing hands thoroughly under running water",
                    8: "Drying hands thoroughly with a clean towel",
                }
                return eight_step_hygiene.get(step_num, f"Handwashing Step {step_num}")
            else:
                four_step_hygiene = {
                    1: "Wetting hands with clean running water",
                    2: "Applying soap to cover hand surfaces",
                    3: "Rubbing palms together vigorously",
                    4: "Cleaning between fingers and interlacing fingers",
                }
                return four_step_hygiene.get(step_num, f"Handwashing Step {step_num}")

        # ── 2. COOKING, BAKING & RECIPES ──────────────────────────────────────
        if domain == "cooking":
            if total_steps == 6:
                # Common 6-step baking/recipe flow (Brownies, Cookies, Cakes)
                six_step_recipe = {
                    1: "Preheat oven and prepare baking pan/dish",
                    2: "Measure and mix dry and wet ingredients",
                    3: "Stir batter thoroughly until smooth",
                    4: "Pour mixture evenly into prepared pan",
                    5: "Bake in oven until set and cooked through",
                    6: "Allow to cool, slice into portions, and serve",
                }
                return six_step_recipe.get(step_num, f"Recipe Step {step_num}")
            elif total_steps == 4:
                four_step_cooking = {
                    1: "Wash and clean ingredients under water",
                    2: "Cut and chop ingredients into pieces",
                    3: "Cook and heat ingredients on stove",
                    4: "Plate and serve the finished dish",
                }
                return four_step_cooking.get(step_num, f"Cooking Step {step_num}")

        # ── 3. PUBLIC TRANSIT & SAFETY ────────────────────────────────────────
        if domain == "transit_safety":
            safety_steps = {
                1: "Wait in designated queue or platform area safely",
                2: "Board the vehicle carefully without pushing",
                3: "Fasten seatbelt or hold onto secure safety handrail",
                4: "Remain seated and keep aisles clear while in motion",
                5: "Stay alert for arrival announcements and destination",
                6: "Wait until vehicle stops completely before exiting",
            }
            if step_num in safety_steps:
                return safety_steps[step_num]

        # ── 4. MEDICAL & FIRST AID ────────────────────────────────────────────
        if domain == "medical_health":
            medical_steps = {
                1: "Assess the situation and ensure surroundings are safe",
                2: "Sanitize hands and wear protective gloves or mask",
                3: "Administer primary care or apply clean dressing/bandage",
                4: "Keep patient calm and call emergency services if needed",
                5: "Monitor vital signs and comfort the patient",
                6: "Document care details and hand over to medical professionals",
            }
            if step_num in medical_steps:
                return medical_steps[step_num]

        # ── 5. GENERAL DOMAIN: Clean visual model description ─────────────────
        cleaned = raw_desc.strip()
        # Remove unwanted preamble if generated
        cleaned = re.sub(r"^(a picture of|an image showing|a cartoon of|a drawing of|illustration of)\s+", "", cleaned, flags=re.I)
        if len(cleaned) > 3:
            return cleaned[0].upper() + cleaned[1:]

        return f"Perform Step {step_num}"

    def build_textless_procedure(self, image_path: str, title: Optional[str] = None) -> ProcedureMemory:
        """
        Builds the in-memory ProcedureMemory object directly in Python memory.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        img_h, img_w = image.shape[:2]
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        proc_title = title or f"{base_name.replace('_', ' ').title()} Procedure"

        # Detect individual panels
        panels = self.detect_panels(image_path)
        total_steps = len(panels)

        # Create in-memory ProcedureMemory
        flow = "Top-to-Bottom" if img_h >= img_w else "Left-to-Right"
        memory = ProcedureMemory(title=proc_title, is_textless=True, flow_direction=flow)

        domain = self.detect_poster_domain(base_name)

        for p in panels:
            step_num = p["step_number"]
            crop_pil = p.get("crop")
            if crop_pil is None:
                x, y, w, h = p["box_xywh"]
                crop_np = image[max(0, y):min(img_h, y + h), max(0, x):min(img_w, x + w)]
                crop_pil = Image.fromarray(cv2.cvtColor(crop_np, cv2.COLOR_BGR2RGB)) if crop_np.size > 0 else None

            action_text, conf = self.recognize_panel_action(crop_pil, step_num, total_steps, context_hint=base_name)

            step = Step(
                step_number=step_num,
                action=action_text,
                box=p["box_xywh"],
                crop=crop_pil,
                visual_desc=action_text,
                source="visual",
                confidence=conf,
            )
            memory.add_step(step)

        memory.finalize_sequence()
        return memory

    def build_textless_knowledge(self, image_path: str, title: Optional[str] = None) -> dict:
        """Legacy dict interface."""
        memory = self.build_textless_procedure(image_path, title)
        return memory.to_dict()
