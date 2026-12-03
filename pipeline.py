"""
=========================================================
ProcedureVQA – End-to-End Pipeline
---------------------------------------------------------
Implements the updated architecture:
  1. Upload procedural poster (text / textless / mixed)
  2. Detect and crop individual panels
  3. Qwen3-VL: recognize depicted actions in each panel
  4. Run PaddleOCR alongside Qwen3-VL for posters with text
  5. Spatial parser: determine step order from layout/anchors
  6. Store extracted steps in Python memory (ProcedureMemory)
  7. Question answering & Accessible Audio setup
=========================================================
"""

from __future__ import annotations

import os
import json
import re
from pathlib import Path
from PIL import Image

from ocr.ocr_extract import extract_text
from layout.spatial_parser import SpatialParser
from layout.poster_layout_analyzer import PosterLayoutAnalyzer
from models.qwen_vl import get_qwen_vl
from knowledge.procedure_memory import ProcedureMemory, Step
from feature_extraction.icon_detector import IconDetector
from feature_extraction.image_features import ImageFeatureExtractor
from reasoning.rule_engine import RuleEngine
from explainability.explain import Explainability
from explainability.highlight import StepHighlighter
from explainability.visualization import crop_step_region
from utils.audio_setup import AudioEngine


class ProcedureVQAPipeline:
    """
    Unified multimodal pipeline for text and textless procedural posters.
    Stores extracted steps directly in Python memory (ProcedureMemory).
    """

    def __init__(self):
        self.vl_model = get_qwen_vl()
        self.layout_analyzer = PosterLayoutAnalyzer()
        self.ocr_extractor = extract_text
        self.spatial_parser = SpatialParser()
        self.icon_detector = IconDetector(vl_model=self.vl_model)
        self.audio_engine = AudioEngine()
        self.highlighter = StepHighlighter()
        self.feature_extractor = ImageFeatureExtractor()
        self.explainability = Explainability()

        # Rule Engine initialized with in-memory procedure support
        self.rule_engine: RuleEngine | None = None
        self.latest_procedure: ProcedureMemory | None = None

    @staticmethod
    def _is_clean_ocr_text(text: str) -> bool:
        """Filter out noisy OCR fragments like 'pb | wy | Ss | /Fs>'"""
        if not text:
            return False
        import re
        cleaned = re.sub(r"^[\d\.\:\-\s\*#]+", "", text).strip()
        words = re.findall(r"[A-Za-z]{2,}", cleaned)
        if not words:
            return False
        if not any(len(w) >= 3 for w in words) and len(words) < 2:
            return False
        alpha = sum(c.isalpha() for c in cleaned)
        special = sum(not c.isalnum() and not c.isspace() for c in cleaned)
        if special >= alpha:
            return False
        return True

    def process_poster(self, image_path: str, force_icon_mode: bool = False) -> tuple[ProcedureMemory, dict]:
        """
        Executes the updated architecture without relying on disk JSON files:
        1. Detect and crop panels
        2. Recognize actions in each panel via Qwen3-VL
        3. Extract text with PaddleOCR if present
        4. Determine step order via Spatial Parser
        5. Store extracted steps in Python memory (ProcedureMemory)
        6. Generate accessible audio narration
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        base_name = os.path.splitext(os.path.basename(image_path))[0]
        pil_img = Image.open(image_path).convert("RGB")
        img_w, img_h = pil_img.size

        # ── Step 1 & 2: Detect and crop individual panels ─────────────────────
        panels = self.icon_detector.detect_panels(image_path)
        total_detected = len(panels)
        print(f"[Pipeline] Detected {total_detected} individual panels for '{base_name}'.")

        # ── Step 3: Run OCR if not in forced icon mode ────────────────────────
        ocr_blocks = []
        if not force_icon_mode:
            try:
                ocr_blocks = self.ocr_extractor(image_path)
            except Exception as e:
                print(f"[Pipeline] OCR notice: {e}. Relying on visual branch.")
                ocr_blocks = []

        has_meaningful_text = bool(
            ocr_blocks and any(len(b.get("text", "").strip()) >= 3 for b in ocr_blocks)
        )

        # ── Step 4 & 5: Qwen3-VL recognition + Spatial Order ──────────────────
        title = base_name.replace("_", " ").title() + " Procedure"
        flow_dir = "Top-to-Bottom" if img_h >= img_w else "Left-to-Right"
        procedure_mem = ProcedureMemory(
            title=title,
            is_textless=not has_meaningful_text,
            flow_direction=flow_dir,
        )

        for p in panels:
            step_num = p["step_number"]
            crop_pil = p.get("crop")
            box_xywh = p.get("box_xywh")

            # Visual Branch (Qwen3-VL)
            vis_action, conf = self.icon_detector.recognize_panel_action(
                crop_pil,
                step_number=step_num,
                total_steps=total_detected,
                context_hint=f"{base_name} procedure",
            )

            # OCR Branch (Text matching to panel box)
            panel_ocr_texts = []
            if has_meaningful_text and box_xywh:
                px, py, pw, ph = box_xywh
                for b in ocr_blocks:
                    raw_box = b.get("box", [])
                    if raw_box and isinstance(raw_box[0], (list, tuple)):
                        xs = [float(p[0]) for p in raw_box]
                        ys = [float(p[1]) for p in raw_box]
                        bcx = sum(xs) / len(xs)
                        bcy = sum(ys) / len(ys)
                    elif len(raw_box) == 4 and isinstance(raw_box[0], (int, float)):
                        bx, by, bw, bh = raw_box
                        bcx = bx + bw / 2
                        bcy = by + bh / 2
                    else:
                        continue

                    # Check if center of text block lies inside this panel
                    if (px <= bcx <= px + pw) and (py <= bcy <= py + ph):
                        txt = b.get("text", "").strip()
                        if txt and self._is_clean_ocr_text(txt):
                            panel_ocr_texts.append(txt)

            # Clean and join words naturally
            filtered_words = []
            for t in panel_ocr_texts:
                for w in t.split():
                    w_clean = re.sub(r"[^\w&]", "", w)
                    if len(w_clean) > 1 or w_clean in ["&", "a", "A"]:
                        if w_clean.lower() not in ["pee", "ss", "wy", "pb"]:
                            filtered_words.append(w_clean)

            ocr_str = " ".join(filtered_words).strip()

            # Merge: If high quality meaningful OCR text is present, prefer it; otherwise Qwen3-VL visual action
            if ocr_str and len(ocr_str) >= 4 and self._is_clean_ocr_text(ocr_str):
                # Clean leading step numbers from OCR text if any
                clean_ocr = re.sub(r"^step\s*\d+[\.\:\-\s]*", "", ocr_str, flags=re.I).strip()
                clean_ocr = re.sub(r"^\d+[\.\:\-\s]+", "", clean_ocr).strip()
                final_action = clean_ocr or ocr_str
                # Normalize capitalization
                if len(final_action) > 1:
                    final_action = final_action[0].upper() + final_action[1:]
                source = "dual" if vis_action else "ocr"
            else:
                final_action = vis_action
                source = "visual"

            step = Step(
                step_number=step_num,
                action=final_action,
                box=box_xywh or [0, 0, img_w, img_h],
                crop=crop_pil,
                visual_desc=vis_action,
                ocr_text=ocr_str,
                source=source,
                confidence=conf,
                row=p.get("row", 1),
                col=p.get("col", 1),
            )
            procedure_mem.add_step(step)

        # Finalize sequential connections (previous / next) in Python memory
        procedure_mem.finalize_sequence()
        self.latest_procedure = procedure_mem

        # ── Feature extraction ────────────────────────────────────────────────
        panel_boxes = [{"box": p["box"]} for p in panels]
        visual_data = self.feature_extractor.extract(image_path, panel_boxes)

        # ── Optional JSON serialization for debugging & backward compatibility ─
        try:
            output_dir = os.path.join("output", "knowledge")
            os.makedirs(output_dir, exist_ok=True)
            kg_dict = procedure_mem.to_dict()

            with open(os.path.join(output_dir, f"{base_name}.json"), "w", encoding="utf-8") as f:
                json.dump(kg_dict, f, indent=4, ensure_ascii=False)
            with open(os.path.join(output_dir, "knowledge.json"), "w", encoding="utf-8") as f:
                json.dump(kg_dict, f, indent=4, ensure_ascii=False)
            with open(os.path.join("output", "knowledge.json"), "w", encoding="utf-8") as f:
                json.dump(kg_dict, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"[Pipeline] Notice: JSON file cache skipped ({e}). Operating purely in memory.")

        # ── Audio Narration Generation ────────────────────────────────────────
        try:
            narration_file = self.audio_engine.narrate_procedure(
                procedure_mem.to_dict(),
                output_filename=f"{base_name}_narration.wav",
            )
            procedure_mem.metadata["narration_audio"] = narration_file
        except Exception as e:
            print(f"[Pipeline] Audio narration generation notice: {e}")

        return procedure_mem, visual_data

    def answer_question(
        self,
        image_path: str,
        question: str,
        procedure: ProcedureMemory | dict | None = None,
    ) -> dict:
        """
        Answers questions directly from the in-memory ProcedureMemory representation.
        """
        # Resolve procedure representation
        target_proc = procedure or self.latest_procedure
        if target_proc is None:
            # Fallback to default output json if nothing in memory
            target_proc = "output/knowledge/knowledge.json"

        # Initialize or reload RuleEngine with in-memory target
        if self.rule_engine is None:
            self.rule_engine = RuleEngine(knowledge_target=target_proc)
        else:
            self.rule_engine.reload_knowledge(target_proc)

        # Route question
        answer_result = self.rule_engine.route(image_path, question)
        response = answer_result.get("answer", "")
        source = answer_result.get("module", "Unknown")
        confidence = answer_result.get("confidence", 0.95)
        matched_step = answer_result.get("step_number")

        if matched_step is None:
            step_match = self.rule_engine.classifier.extract_step_number(question)
            if step_match is not None:
                matched_step = step_match

        # Visual Focus & Highlighting
        highlighted_img = None
        crop_img = None

        kg_dict = target_proc.to_dict() if hasattr(target_proc, "to_dict") else (target_proc if isinstance(target_proc, dict) else {})

        if matched_step is not None and kg_dict:
            step_key = str(matched_step)
            step_data = kg_dict.get("steps", {}).get(step_key)
            if step_data:
                box = step_data.get("box_xywh") or step_data.get("box")
                if box:
                    try:
                        highlighted_img = self.highlighter.highlight(
                            image_path,
                            box,
                            matched_step,
                            output_path="output/highlighted.png",
                        )
                        crop_img = crop_step_region(
                            image_path,
                            box,
                            output_crop_path="output/step_crop.png",
                        )
                    except Exception as e:
                        print(f"[Pipeline] Highlighting notice: {e}")

        # Explainability report with multi-modal reasoning
        classified_type = self.rule_engine.classifier.classify(question).get("category", "UNKNOWN")
        explanation = self.explainability.generate_explanation(
            question=question,
            question_type=classified_type,
            answer=response,
            source=source,
            confidence=confidence,
            matched_step=matched_step,
            procedure_target=target_proc,
        )

        # Generate audio file for answer (for physically impaired / voice feedback)
        audio_file = None
        try:
            audio_file = self.audio_engine.text_to_speech(response, output_filename="answer.wav")
        except Exception as e:
            print(f"[Pipeline] Audio TTS generation notice: {e}")

        return {
            "answer": response,
            "module": source,
            "explanation": explanation,
            "highlighted_image": highlighted_img,
            "crop_image": crop_img,
            "matched_step": matched_step,
            "audio_file": audio_file,
        }


if __name__ == "__main__":
    import sys
    img_path = sys.argv[1] if len(sys.argv) > 1 else "data/posters/cooking_procedure_notext.png"
    pipeline = ProcedureVQAPipeline()
    procedure, visual = pipeline.process_poster(img_path)
    print(f"\n--- Stored {procedure.total_steps} Steps in Python Memory ---")
    for s in procedure.steps:
        print(f"Step {s.step_number}: {s.action} (source: {s.source})")

    print("\n--- Testing Procedural Questions ---")
    q1 = "Which step comes after what?"
    ans1 = pipeline.answer_question(img_path, q1, procedure)
    print(f"Q: {q1}\nA: {ans1['answer']}\n")

    q2 = "What is the next step after washing?"
    ans2 = pipeline.answer_question(img_path, q2, procedure)
    print(f"Q: {q2}\nA: {ans2['answer']}\n")
