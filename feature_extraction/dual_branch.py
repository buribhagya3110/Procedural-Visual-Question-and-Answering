"""
=========================================================
ProcedureVQA – Dual-Branch Panel Recognizer
---------------------------------------------------------
Branch A:  PaddleOCR / Tesseract
           Extract text + step numbers from each panel.

Branch B:  Qwen3-VL (or BLIP fallback)
           Describe the visual action in each panel,
           running the model on EACH panel individually.

Merger:    Step Extraction & Validation
           Combine both branches using confidence scores.
           OCR text wins when high-confidence text present.
           Visual description used when text absent/low-conf.
=========================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from PIL import Image


# ─── lazy imports (avoid loading heavy models at import time) ────────────────
def _get_qwen():
    from models.qwen_vl import get_qwen_vl
    return get_qwen_vl()

def _do_ocr(image_path: str):
    from ocr.ocr_extract import extract_text
    return extract_text(image_path)


# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PanelResult:
    """Combined result for one panel after merging both branches."""
    panel_index  : int
    step_number  : int
    action       : str          # final merged action description
    ocr_text     : str = ""     # raw OCR text from this panel
    visual_desc  : str = ""     # raw visual description from VL model
    ocr_conf     : float = 0.0  # confidence that OCR text is meaningful
    visual_conf  : float = 0.0
    source       : str = "none" # "ocr", "visual", "merged"
    box          : tuple = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "step_number": self.step_number,
            "action"     : self.action,
            "ocr_text"   : self.ocr_text,
            "visual_desc": self.visual_desc,
            "source"     : self.source,
            "box"        : list(self.box),
            "previous"   : self.step_number - 1 if self.step_number > 1 else None,
            "next"       : self.step_number + 1,  # caller corrects last step
        }


# ─────────────────────────────────────────────────────────────────────────────
class DualBranchRecognizer:
    """
    Runs both OCR and visual recognition branches in parallel
    (sequentially for safety on single-core / low-RAM devices)
    and merges results into a clean list of PanelResult objects.
    """

    # Minimum printable characters for OCR text to be considered useful
    _OCR_MIN_CHARS = 4

    def __init__(self, vl_model=None):
        """
        Parameters
        ----------
        vl_model : QwenVLModel | None
            If None, will lazy-load on first call.
        """
        self._vl = vl_model   # injected or lazy-loaded

    @property
    def vl_model(self):
        if self._vl is None:
            self._vl = _get_qwen()
        return self._vl

    # ── main entry-point ─────────────────────────────────────────────────────

    def recognize(
        self,
        panels,                 # list[Panel] from PosterLayoutAnalyzer
        image_path: str,
        has_text: bool = True,
    ) -> list[PanelResult]:
        """
        Parameters
        ----------
        panels     : list of Panel objects (already sorted in reading order)
        image_path : full path to the poster image (for whole-image OCR)
        has_text   : if False, skip whole-image OCR and rely on visual branch

        Returns
        -------
        Ordered list of PanelResult, one per panel, sorted by step_number.
        """
        # ── Branch A: OCR ────────────────────────────────────────────────────
        panel_texts: dict[int, str] = {}   # panel_index → cleaned text
        if has_text:
            panel_texts = self._ocr_panels(panels, image_path)

        # ── Branch B: Visual description (per panel) ─────────────────────────
        visual_descs: dict[int, str] = {}
        total = len(panels)
        for panel in panels:
            desc = self._describe_panel(panel, total)
            visual_descs[panel.index] = desc

        # ── Merge ────────────────────────────────────────────────────────────
        results = []
        for panel in panels:
            ocr_raw  = panel_texts.get(panel.index, "")
            vis_raw  = visual_descs.get(panel.index, "")
            merged   = self._merge(panel, ocr_raw, vis_raw)
            results.append(merged)

        # Fix "next" on last step
        if results:
            results[-1].to_dict   # trigger once, ignore return
            # Patch next pointer
            last = results[-1]
            last_dict_next = None   # will be applied in pipeline

        return results

    # ── Branch A helpers ─────────────────────────────────────────────────────

    def _ocr_panels(
        self, panels, image_path: str
    ) -> dict[int, str]:
        """
        Run OCR on the full image and then map each text block
        to the panel whose bounding box contains it.
        """
        try:
            blocks = _do_ocr(image_path)
        except Exception as e:
            print(f"  OCR error: {e}")
            return {}

        # blocks = list of {"text":..., "box":[x,y,w,h], ...}
        panel_texts: dict[int, list[str]] = {p.index: [] for p in panels}

        for block in blocks:
            btext = block.get("text", "").strip()
            if not btext:
                continue
            bx, by, bw, bh = block.get("box", [0, 0, 0, 0])
            bcx = bx + bw / 2
            bcy = by + bh / 2

            best_panel = None
            for panel in panels:
                px, py, pw, ph = panel.box
                if px <= bcx <= px + pw and py <= bcy <= py + ph:
                    best_panel = panel
                    break

            if best_panel is not None:
                panel_texts[best_panel.index].append(btext)

        return {
            idx: " | ".join(texts)
            for idx, texts in panel_texts.items()
            if texts
        }

    # ── Branch B helpers ─────────────────────────────────────────────────────

    def _describe_panel(self, panel, total_steps: int) -> str:
        """Run the VL model on a single panel crop."""
        try:
            desc = self.vl_model.describe_panel(
                panel.crop,
                step_number = panel.step_number,
                total_steps = total_steps,
            )
            return desc.strip()
        except Exception as e:
            print(f"  Visual desc error for panel {panel.index}: {e}")
            return ""

    # ── Merger ───────────────────────────────────────────────────────────────

    def _merge(self, panel, ocr_raw: str, vis_raw: str) -> PanelResult:
        """
        Decide the final action description from OCR and visual branches.
        Decision rules (in priority order):
          1. If OCR has ≥ MIN_CHARS meaningful text → use OCR text
             (clean numbers/arrows first)
          2. Else if visual description is non-empty → use visual
          3. Else combine both with a separator
        """
        ocr_clean = self._clean_ocr(ocr_raw)
        ocr_conf  = self._ocr_confidence(ocr_clean)
        vis_conf  = 0.7 if vis_raw else 0.0

        if ocr_conf >= 0.5 and len(ocr_clean) >= self._OCR_MIN_CHARS:
            # Enrich: if visual adds info not in OCR, append it
            action = ocr_clean
            source = "ocr"
            if vis_raw and vis_raw.lower() not in ocr_clean.lower():
                # Append short visual qualifier if it's distinctive
                if len(vis_raw) < 80:
                    action = f"{ocr_clean} ({vis_raw})"
                source = "merged"
        elif vis_raw:
            action = vis_raw
            source = "visual"
        elif ocr_clean:
            action = ocr_clean
            source = "ocr"
        else:
            action = f"Step {panel.step_number}"
            source = "none"

        return PanelResult(
            panel_index  = panel.index,
            step_number  = panel.step_number,
            action       = action,
            ocr_text     = ocr_raw,
            visual_desc  = vis_raw,
            ocr_conf     = ocr_conf,
            visual_conf  = vis_conf,
            source       = source,
            box          = panel.box,
        )

    @staticmethod
    def _clean_ocr(text: str) -> str:
        """Remove pure-digit step numbers, arrows, and excess whitespace."""
        text = re.sub(r"^\d+[\.\):\-]?\s*", "", text)   # leading number
        text = re.sub(r"[→→▶►»>]+", " ", text)           # arrows
        text = re.sub(r"\s{2,}", " ", text).strip()
        return text

    @staticmethod
    def _ocr_confidence(text: str) -> float:
        """Heuristic confidence that OCR text is meaningful prose."""
        if not text:
            return 0.0
        alpha = sum(c.isalpha() for c in text)
        if alpha < 3:
            return 0.1
        ratio = alpha / len(text)
        return min(1.0, ratio * 1.2)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from layout.poster_layout_analyzer import PosterLayoutAnalyzer

    path = sys.argv[1] if len(sys.argv) > 1 else "data/posters/hand wash.jpeg"
    analyzer = PosterLayoutAnalyzer(debug_dir="output/debug")
    panels   = analyzer.analyze(path)
    print(f"Panels: {len(panels)}")

    recognizer = DualBranchRecognizer()
    results    = recognizer.recognize(panels, path)

    print("\n── Step Extraction Results ──")
    for r in results:
        print(f"  Step {r.step_number}: {r.action!r}  [{r.source}]")
