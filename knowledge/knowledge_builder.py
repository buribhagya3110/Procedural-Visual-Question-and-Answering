"""
Knowledge Builder
-----------------
Converts extracted procedural steps into a consistent knowledge graph
with title, structured steps, warnings, notes, and metadata.
"""

import json
import os


class KnowledgeBuilder:
    def __init__(self):
        self.knowledge = {}

    def _clean_text(self, text):
        if text is None:
            return ""
        return " ".join(str(text).split())

    def _build_step(self, step_number, action, box, confidence, previous_step, next_step):
        action = self._clean_text(action)
        return {
            "step_number": step_number,
            "text": f"Step {step_number}: {action}",
            "action": action,
            "box": box or [],
            "confidence": float(confidence) if confidence is not None else 1.0,
            "previous": previous_step,
            "next": next_step,
        }

    def _detect_warning(self, text):
        warnings = [
            "warning",
            "danger",
            "caution",
            "alert",
            "do not",
            "don't",
            "never",
            "stop",
            "risk",
        ]
        lower_text = text.lower()
        return any(keyword in lower_text for keyword in warnings)

    def _detect_note(self, text):
        notes = [
            "note",
            "tip",
            "remember",
            "important",
            "ensure",
            "always",
            "recommend",
            "info",
        ]
        lower_text = text.lower()
        return any(keyword in lower_text for keyword in notes)

    def build(self, title, parsed_steps):
        """Builds the knowledge graph from parsed procedural steps."""
        title = self._clean_text(title) or "Untitled Procedure"
        knowledge = {
            "title": title,
            "steps": {},
            "warnings": [],
            "notes": [],
            "metadata": {},
        }

        step_numbers = [step["step_number"] for step in parsed_steps if step.get("step_number") is not None]
        ordered_numbers = sorted(set(step_numbers))

        for index, step_number in enumerate(ordered_numbers):
            step_item = next((step for step in parsed_steps if step["step_number"] == step_number), None)
            if step_item is None:
                continue
            previous_step = ordered_numbers[index - 1] if index > 0 else None
            next_step = ordered_numbers[index + 1] if index < len(ordered_numbers) - 1 else None
            knowledge["steps"][str(step_number)] = self._build_step(
                step_number=step_number,
                action=step_item.get("action", ""),
                box=step_item.get("box", []),
                confidence=step_item.get("confidence", 1.0),
                previous_step=previous_step,
                next_step=next_step,
            )

        for step in knowledge["steps"].values():
            if self._detect_warning(step["action"]):
                knowledge["warnings"].append(step["action"])
            if self._detect_note(step["action"]):
                knowledge["notes"].append(step["action"])

        step_keys = sorted([int(key) for key in knowledge["steps"].keys()])
        knowledge["metadata"] = {
            "title": title,
            "start_step": step_keys[0] if step_keys else None,
            "end_step": step_keys[-1] if step_keys else None,
            "total_steps": len(step_keys),
            "contains_warning": bool(knowledge["warnings"]),
            "contains_notes": bool(knowledge["notes"]),
            "detected_step_numbers": step_keys,
        }

        self.knowledge = knowledge
        return knowledge

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.knowledge, handle, indent=4, ensure_ascii=False)
        return path


if __name__ == "__main__":
    builder = KnowledgeBuilder()
    steps = [
        {"step_number": 1, "action": "Wash hands", "box": [[10, 10], [100, 10], [100, 40], [10, 40]], "confidence": 0.95},
        {"step_number": 2, "action": "Rinse with water", "box": [[10, 80], [220, 80], [220, 110], [10, 110]], "confidence": 0.97},
    ]
    graph = builder.build("Hand Washing Procedure", steps)
    builder.save("output/knowledge/sample.json")
    print(graph)
