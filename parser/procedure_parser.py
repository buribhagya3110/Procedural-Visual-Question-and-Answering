"""
=========================================================
ProcedureVQA
Robust Procedure Parser
=========================================================
Parses OCR results and normalizes them into the structured
Knowledge Graph format. Handles numbered and non-numbered posters
gracefully, ensuring no text guidelines are lost.
=========================================================
"""

import re

class RobustProcedureParser:
    def __init__(self):
        pass

    def clean_step_text(self, text):
        """
        Cleans step text and extracts the step number and clean action.
        Examples:
        - "Step 1: Wash hands" -> (1, "Wash hands")
        - "2. Dry hands"       -> (2, "Dry hands")
        - "3 Rinse"            -> (3, "Rinse")
        """
        text = text.strip()
        
        # Pattern 1: "Step 1:" / "Step 1 -" / "Step 1 Action"
        match1 = re.match(r"^step\s*(\d+)[\s\.\-:]*(.*)$", text, re.IGNORECASE)
        if match1:
            return int(match1.group(1)), match1.group(2).strip()
            
        # Pattern 2: "1. Action" / "1: Action" / "1 - Action"
        match2 = re.match(r"^(\d+)[\s\.\-:]+(.*)$", text)
        if match2:
            return int(match2.group(1)), match2.group(2).strip()
            
        # Pattern 3: Starts with a number (e.g. "1 Action")
        match3 = re.match(r"^(\d+)\s+(.*)$", text)
        if match3:
            return int(match3.group(1)), match3.group(2).strip()
            
        return None, text

    def is_warning(self, text):
        lower = text.lower()
        warning_words = ["warning", "caution", "danger", "risk", "alert", "do not", "never", "avoid"]
        return any(w in lower for w in warning_words)

    def is_note(self, text):
        lower = text.lower()
        note_words = ["note", "remember", "important", "tip", "info", "guideline", "recommend"]
        return any(w in lower for w in note_words)

    def parse_to_knowledge_graph(self, ocr_result, flow_direction="Top-Bottom"):
        # We sort ocr_result based on top-to-bottom and left-to-right reading order
        sorted_ocr = sorted(
            ocr_result,
            key=lambda item: (item.get("y", 0), item.get("x", 0))
        )

        title = ""
        steps_list = []
        warnings = []
        notes = []

        # 1. Distribute OCR elements
        for item in sorted_ocr:
            text = item["text"].strip()
            if not text:
                continue
            
            # Check if it could be a title
            # (longer text, doesn't start with numbers, not a warning/note)
            if title == "" and len(text) > 5:
                num, _ = self.clean_step_text(text)
                if num is None and not self.is_warning(text) and not self.is_note(text):
                    title = text
                    continue
            
            if self.is_warning(text):
                warnings.append(text)
            elif self.is_note(text):
                notes.append(text)
            else:
                steps_list.append(item)

        # If title is still empty, set a generic one based on the first text block
        if not title and sorted_ocr:
            title = sorted_ocr[0]["text"]
            # Remove from steps if it was added
            steps_list = [s for s in steps_list if s["text"] != title]

        # 2. Build steps dict
        normalized_steps = {}
        idx = 1
        for s_item in steps_list:
            text = s_item["text"].strip()
            if not text:
                continue
            
            step_num, action = self.clean_step_text(text)
            
            if step_num is None:
                # If no explicit step number, use sequential index
                step_num = idx
                idx += 1
            else:
                # If there's an explicit step number, sync our counter
                idx = max(idx, step_num + 1)
                
            normalized_steps[str(step_num)] = {
                "step_number": step_num,
                "action": action if action else text,
                "box": s_item["box"],
                "confidence": s_item.get("confidence", 1.0),
                "previous": None,
                "next": None
            }

        # Sort step keys numerically to ensure sequence integrity
        sorted_keys = sorted(normalized_steps.keys(), key=lambda k: int(k))
        
        # Establish double-linked list connections
        for i, key in enumerate(sorted_keys):
            if i > 0:
                normalized_steps[key]["previous"] = sorted_keys[i - 1]
            if i < len(sorted_keys) - 1:
                normalized_steps[key]["next"] = sorted_keys[i + 1]

        # Final structured knowledge graph
        knowledge_graph = {
            "title": title or "Procedural Poster Guide",
            "metadata": {
                "total_steps": len(normalized_steps),
                "flow_direction": flow_direction
            },
            "steps": normalized_steps,
            "warnings": warnings,
            "notes": notes
        }
        
        return knowledge_graph
