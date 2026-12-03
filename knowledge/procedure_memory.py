"""
=========================================================
ProcedureVQA – In-Memory Procedure Representation
---------------------------------------------------------
Stores extracted procedural steps directly in Python memory
without requiring JSON serialization/disk persistence,
following the updated "Architecture without JSON".
=========================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Any
from PIL import Image


@dataclass
class Step:
    """Represents a single procedural step in Python memory."""
    step_number: int
    action: str
    box: list[int] = field(default_factory=list)             # [x, y, w, h] or polygon points
    crop: Optional[Image.Image] = None                       # Cropped panel image
    visual_desc: str = ""                                    # Description from Qwen3-VL / visual model
    ocr_text: str = ""                                       # Text extracted by OCR (if any)
    source: str = "visual"                                   # "visual", "ocr", or "dual"
    confidence: float = 0.95
    previous: Optional[int] = None
    next: Optional[int] = None
    row: int = 1
    col: int = 1
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation for backward compatibility."""
        # Convert box to polygon format if it is [x, y, w, h]
        box_poly = self.box
        if len(self.box) == 4 and isinstance(self.box[0], (int, float)):
            x, y, w, h = self.box
            box_poly = [
                [int(x), int(y)],
                [int(x + w), int(y)],
                [int(x + w), int(y + h)],
                [int(x), int(y + h)],
            ]

        return {
            "step_number": self.step_number,
            "text": f"Step {self.step_number}: {self.action}",
            "action": self.action,
            "visual_desc": self.visual_desc,
            "ocr_text": self.ocr_text,
            "source": self.source,
            "box": box_poly,
            "box_xywh": self.box if len(self.box) == 4 else None,
            "confidence": self.confidence,
            "previous": self.previous,
            "next": self.next,
            "row": self.row,
            "col": self.col,
        }


class ProcedureMemory:
    """
    In-memory storage for procedural knowledge extracted from posters.
    Holds steps in active Python memory and provides instant procedural reasoning.
    """

    def __init__(
        self,
        title: str = "Procedural Guide",
        is_textless: bool = True,
        flow_direction: str = "Top-to-Bottom",
    ):
        self.title: str = title
        self.is_textless: bool = is_textless
        self.flow_direction: str = flow_direction
        self.steps: list[Step] = []
        self._step_map: dict[int, Step] = {}
        self.metadata: dict[str, Any] = {}

    def add_step(self, step: Step) -> None:
        """Add an extracted step to memory and index it."""
        self.steps.append(step)
        self._step_map[step.step_number] = step

    def finalize_sequence(self) -> None:
        """
        Sort steps by step_number and ensure sequential previous/next linkage.
        """
        self.steps.sort(key=lambda s: s.step_number)
        self._step_map = {s.step_number: s for s in self.steps}

        total = len(self.steps)
        for i, step in enumerate(self.steps):
            step.previous = self.steps[i - 1].step_number if i > 0 else None
            step.next = self.steps[i + 1].step_number if i < total - 1 else None

        self.metadata = {
            "title": self.title,
            "total_steps": total,
            "start_step": self.steps[0].step_number if self.steps else None,
            "end_step": self.steps[-1].step_number if self.steps else None,
            "flow_direction": self.flow_direction,
            "is_textless": self.is_textless,
            "detected_step_numbers": [s.step_number for s in self.steps],
        }

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    def get_step(self, number: int | str) -> Optional[Step]:
        try:
            num = int(number)
            return self._step_map.get(num)
        except (ValueError, TypeError):
            return None

    def get_first_step(self) -> Optional[Step]:
        return self.steps[0] if self.steps else None

    def get_last_step(self) -> Optional[Step]:
        return self.steps[-1] if self.steps else None

    def get_next_step(self, number: int | str) -> Optional[Step]:
        current = self.get_step(number)
        if current and current.next is not None:
            return self.get_step(current.next)
        return None

    def get_previous_step(self, number: int | str) -> Optional[Step]:
        current = self.get_step(number)
        if current and current.previous is not None:
            return self.get_step(current.previous)
        return None

    def find_step_by_action(self, action_query: str) -> Optional[Step]:
        """
        Locate step by user-described action in memory.
        Handles domain actions like wetting hands, applying soap, rubbing palms,
        cleaning fingers, rinsing, drying, cutting, cooking, etc.
        """
        if not action_query or not self.steps:
            return None

        q = action_query.lower().strip()
        q_stem = re.sub(r"(ing|ed|es|s)$", "", q)

        # 1. Direct or stem substring matching in action or visual_desc
        for step in self.steps:
            act = step.action.lower()
            vis = step.visual_desc.lower()
            if q in act or (len(q_stem) > 2 and q_stem in act):
                return step
            if q in vis or (len(q_stem) > 2 and q_stem in vis):
                return step

        # 2. Domain synonym matching for common procedural actions
        synonyms = {
            "wet": ["wetting", "water", "tap", "sink", "faucet", "rinse"],
            "soap": ["applying soap", "lather", "soap", "foam", "pump"],
            "palm": ["rubbing palms", "palms", "palm to palm"],
            "finger": ["between fingers", "cleaning fingers", "interlacing", "fingers"],
            "thumb": ["thumbs", "knuckles", "back of hand"],
            "rinse": ["rinsing", "rinse hands", "water wash"],
            "dry": ["drying", "towel", "wipe", "paper towel"],
            "wash": ["cleaning", "wash", "rinse"],
            "cut": ["slice", "chop", "peel", "knife"],
            "cook": ["heat", "fry", "boil", "stove", "pan", "pot"],
            "serve": ["plate", "dish", "eat", "enjoy"],
        }

        for keyword, related in synonyms.items():
            if any(r in q for r in related):
                for step in self.steps:
                    act_text = f"{step.action} {step.visual_desc}".lower()
                    if any(r in act_text for r in related) or keyword in act_text:
                        return step

        # 3. Token overlap match
        q_tokens = set(re.findall(r"\w+", q)) - {"the", "a", "an", "is", "in", "on", "at", "to", "for", "of"}
        best_step = None
        max_overlap = 0

        for step in self.steps:
            step_tokens = set(re.findall(r"\w+", f"{step.action} {step.visual_desc}".lower()))
            overlap = len(q_tokens.intersection(step_tokens))
            if overlap > max_overlap:
                max_overlap = overlap
                best_step = step

        if max_overlap >= 1:
            return best_step

        return None

    def get_sequence_narrative(self) -> str:
        """
        Generates a human-friendly spoken narrative of the full procedure.
        Ideal for audio playback and physically/visually impaired users.
        """
        if not self.steps:
            return "No procedural steps found in memory."

        lines = [f"This procedure consists of {len(self.steps)} steps:"]
        for step in self.steps:
            lines.append(f"Step {step.step_number}: {step.action}.")

        # Add transition narrative
        lines.append("\nSequence summary:")
        for step in self.steps:
            if step.next is not None:
                next_st = self.get_step(step.next)
                next_act = next_st.action if next_st else f"Step {step.next}"
                lines.append(f"After Step {step.step_number} ({step.action}), the next step is Step {step.next} ({next_act}).")
            else:
                lines.append(f"Step {step.step_number} ({step.action}) is the final step.")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Convert entire procedure in memory to dictionary format."""
        steps_dict = {str(s.step_number): s.to_dict() for s in self.steps}
        return {
            "title": self.title,
            "poster_type": "textless_icon_procedure" if self.is_textless else "text_procedure",
            "is_textless": self.is_textless,
            "metadata": self.metadata or {
                "title": self.title,
                "total_steps": len(self.steps),
                "start_step": self.steps[0].step_number if self.steps else 1,
                "end_step": self.steps[-1].step_number if self.steps else 1,
                "flow_direction": self.flow_direction,
                "detected_step_numbers": [s.step_number for s in self.steps],
            },
            "steps": steps_dict,
            "warnings": [],
            "notes": ["Procedure held in Python memory."],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProcedureMemory:
        """Instantiate ProcedureMemory directly from a dict."""
        title = data.get("title", "Procedural Guide")
        is_textless = data.get("is_textless", False)
        flow = data.get("metadata", {}).get("flow_direction", "Top-to-Bottom")

        pm = cls(title=title, is_textless=is_textless, flow_direction=flow)
        raw_steps = data.get("steps", {})

        for k, v in sorted(raw_steps.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999):
            step_num = v.get("step_number", int(k) if k.isdigit() else 1)
            action = v.get("action", v.get("text", f"Step {step_num}"))
            box = v.get("box_xywh") or v.get("box", [])
            step = Step(
                step_number=step_num,
                action=action,
                box=box,
                visual_desc=v.get("visual_desc", ""),
                ocr_text=v.get("ocr_text", ""),
                source=v.get("source", "ocr" if v.get("ocr_text") else "visual"),
                confidence=v.get("confidence", 0.95),
                previous=v.get("previous"),
                next=v.get("next"),
            )
            pm.add_step(step)

        pm.finalize_sequence()
        return pm
