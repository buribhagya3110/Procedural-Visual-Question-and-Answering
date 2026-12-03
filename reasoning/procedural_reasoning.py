"""
=========================================================
ProcedureVQA
Procedural Reasoning Engine
=========================================================
Answers procedural questions using the knowledge graph,
including predicting which step comes after what based on
step numbers or user-specified actions.
=========================================================
"""

import json
import os
import re
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


class ProceduralReasoner:
    def __init__(self):
        self.knowledge = {}

    def load_knowledge(self, target="output/knowledge/knowledge.json"):
        if hasattr(target, "to_dict"):
            self.knowledge = target.to_dict()
            return
        elif isinstance(target, dict):
            self.knowledge = target
            return

        if not os.path.exists(target):
            raise FileNotFoundError(f"Knowledge file not found: {target}")

        with open(target, "r", encoding="utf-8") as file:
            self.knowledge = json.load(file)

    def get_title(self):
        return self.knowledge.get("title", "Procedural Guide")

    def get_total_steps(self):
        metadata = self.knowledge.get("metadata", {})
        if "total_steps" in metadata:
            return metadata["total_steps"]
        return len(self.knowledge.get("steps", {}))

    def get_step(self, number):
        if number is None:
            return None
        return self.knowledge.get("steps", {}).get(str(number))

    def get_first_step(self):
        steps = self.knowledge.get("steps", {})
        if not steps:
            return None
        sorted_keys = sorted(steps.keys(), key=lambda x: int(x) if x.isdigit() else 999)
        return steps.get(sorted_keys[0])

    def get_last_step(self):
        steps = self.knowledge.get("steps", {})
        if not steps:
            return None
        sorted_keys = sorted(steps.keys(), key=lambda x: int(x) if x.isdigit() else 999)
        return steps.get(sorted_keys[-1])

    def get_next_step(self, number):
        current = self.get_step(number)
        if current is None:
            return None
        next_step = current.get("next")
        if next_step is None:
            return None
        return self.get_step(next_step)

    def get_previous_step(self, number):
        current = self.get_step(number)
        if current is None:
            return None
        previous_step = current.get("previous")
        if previous_step is None:
            return None
        return self.get_step(previous_step)

    def find_step_by_action(self, action_query):
        """
        Matches a user-referenced action (e.g. 'washing', 'cut', 'cook')
        to a step in the knowledge graph.
        """
        if not action_query:
            return None

        q = action_query.lower().strip()
        q_root = re.sub(r"(ing|ed|es|s)$", "", q)  # basic stemming

        steps = self.knowledge.get("steps", {})
        # 1. Exact or stem substring match
        for step_key, step_data in sorted(steps.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999):
            action_text = step_data.get("action", "").lower()
            if q in action_text or (len(q_root) > 2 and q_root in action_text):
                return step_data

        # 2. Token overlap match
        q_tokens = set(re.findall(r"\w+", q))
        best_step = None
        best_overlap = 0
        for step_key, step_data in steps.items():
            action_tokens = set(re.findall(r"\w+", step_data.get("action", "").lower()))
            overlap = len(q_tokens & action_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_step = step_data

        return best_step if best_overlap > 0 else None

    def get_full_sequence_explanation(self):
        """
        Explains which step comes after what across the entire procedure.
        """
        steps = self.knowledge.get("steps", {})
        if not steps:
            return "No procedural steps are recorded in the knowledge graph.", None

        sorted_keys = sorted(steps.keys(), key=lambda x: int(x) if x.isdigit() else 999)
        lines = [f"Based on the procedural flow for '{self.get_title()}':"]

        for i, key in enumerate(sorted_keys):
            curr = steps[key]
            nxt_num = curr.get("next")
            if nxt_num is not None and str(nxt_num) in steps:
                nxt = steps[str(nxt_num)]
                lines.append(f"• Step {curr['step_number']} ({curr['action']}) is followed by Step {nxt['step_number']} ({nxt['action']}).")
            else:
                lines.append(f"• Step {curr['step_number']} ({curr['action']}) is the final step.")

        # Focus highlight on first step transition or Step 2
        target_step = 2 if len(sorted_keys) > 1 else 1
        return "\n".join(lines), target_step

    def answer_with_meta(self, classified):
        """
        Returns a tuple: (answer_string, matched_step_number)
        """
        category = classified.get("category", "UNKNOWN")
        step_number = classified.get("step_number")
        referenced_action = classified.get("referenced_action")

        if category == "TITLE":
            return f"The procedure title is: {self.get_title()}", None

        elif category == "COUNT":
            return f"There are {self.get_total_steps()} steps in this procedure.", None

        elif category == "SEQUENCE":
            return self.get_full_sequence_explanation()

        elif category == "FIRST":
            first = self.get_first_step()
            if first:
                return f"The first step is Step {first['step_number']}: {first['action']}.", first["step_number"]
            return "No initial step found.", None

        elif category == "LAST":
            last = self.get_last_step()
            if last:
                return f"The final step is Step {last['step_number']}: {last['action']}.", last["step_number"]
            return "No concluding step found.", None

        elif category == "STEP":
            if step_number is None and referenced_action:
                matched = self.find_step_by_action(referenced_action)
                if matched:
                    return f"Step {matched['step_number']}: {matched['action']}", matched["step_number"]

            step = self.get_step(step_number) if step_number else self.get_first_step()
            if step:
                return f"Step {step['step_number']}: {step['action']}", step["step_number"]
            return f"Step {step_number} was not found in the procedure.", None

        elif category == "NEXT":
            curr_step = None
            if step_number is not None:
                curr_step = self.get_step(step_number)
            elif referenced_action:
                curr_step = self.find_step_by_action(referenced_action)

            # If user didn't specify step number or action, assume next after Step 1
            if curr_step is None:
                first = self.get_first_step()
                if first and first.get("next"):
                    curr_step = first
                else:
                    return "Please specify which step or action you want to find the next step for.", None

            next_step = self.get_next_step(curr_step["step_number"])
            if next_step is None:
                return f"Step {curr_step['step_number']} ({curr_step['action']}) is the last step. There are no subsequent steps.", curr_step["step_number"]

            return (
                f"The next step after Step {curr_step['step_number']} ({curr_step['action']}) is "
                f"Step {next_step['step_number']}: {next_step['action']}.",
                next_step["step_number"]
            )

        elif category == "PREVIOUS":
            curr_step = None
            if step_number is not None:
                curr_step = self.get_step(step_number)
            elif referenced_action:
                curr_step = self.find_step_by_action(referenced_action)

            if curr_step is None:
                return "Please specify which step or action you want to find the previous step for.", None

            prev_step = self.get_previous_step(curr_step["step_number"])
            if prev_step is None:
                return f"Step {curr_step['step_number']} ({curr_step['action']}) is the initial step. There is no preceding step.", curr_step["step_number"]

            return (
                f"The step before Step {curr_step['step_number']} ({curr_step['action']}) is "
                f"Step {prev_step['step_number']}: {prev_step['action']}.",
                prev_step["step_number"]
            )

        elif category == "WARNING":
            warnings = self.knowledge.get("warnings", [])
            if warnings:
                return "Warnings: " + " | ".join(warnings), None
            return "No specific warnings are listed for this procedure.", None

        elif category == "NOTE":
            notes = self.knowledge.get("notes", [])
            if notes:
                return "Notes: " + " | ".join(notes), None
            return "No additional notes are listed for this procedure.", None

        return "Procedural question type not supported.", None

    def answer(self, question):
        ans, _ = self.answer_with_meta(question)
        return ans