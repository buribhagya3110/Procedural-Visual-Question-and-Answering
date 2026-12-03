"""
Question Answering Module
-------------------------
Loads a saved procedural knowledge graph and answers natural
language questions about the poster procedure, including next-step
predictions based on step numbers or user-specified actions.
"""

import json
import os
import re


class QuestionAnswer:
    def __init__(self):
        self.knowledge = None

    def load_knowledge(self, json_path):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Knowledge JSON not found: {json_path}")
        with open(json_path, "r", encoding="utf-8") as handle:
            self.knowledge = json.load(handle)
        return self.knowledge

    def _normalize_question(self, question):
        return " ".join(str(question).strip().split()).lower()

    def _choose_step(self, question):
        match = re.search(r"step\s*(\d+)", question)
        if match:
            return str(int(match.group(1)))
        match_num = re.search(r"(?:after|before)\s*(\d+)", question)
        if match_num:
            return str(int(match_num.group(1)))
        return None

    def _format_step(self, step_number, action):
        return f"Step {step_number}: {action.strip()}"

    def _list_all_steps(self):
        if not self.knowledge or "steps" not in self.knowledge:
            return "No steps are available."
        output = []
        for step_key in sorted(self.knowledge["steps"].keys(), key=lambda x: int(x) if x.isdigit() else 999):
            action = self.knowledge["steps"][step_key].get("action", "").strip()
            if not action:
                action = "[No text detected]"
            output.append(self._format_step(step_key, action))
        return "\n".join(output)

    def _find_step_by_action(self, query):
        if not self.knowledge or "steps" not in self.knowledge:
            return None
        q = query.lower()
        q_root = re.sub(r"(ing|ed|es|s)$", "", q)
        for key, s in self.knowledge["steps"].items():
            act = s.get("action", "").lower()
            if q in act or (len(q_root) > 2 and q_root in act):
                return str(key)
        return None

    def _explain_sequence(self):
        if not self.knowledge or "steps" not in self.knowledge:
            return "No procedural steps found in the knowledge graph."
        steps = self.knowledge["steps"]
        title = self.knowledge.get("title", "Procedure")
        lines = [f"Based on the procedural flow for '{title}':"]
        sorted_keys = sorted(steps.keys(), key=lambda x: int(x) if x.isdigit() else 999)
        for key in sorted_keys:
            curr = steps[key]
            nxt = curr.get("next")
            if nxt and str(nxt) in steps:
                lines.append(f"• Step {curr['step_number']} ({curr['action']}) is followed by Step {nxt} ({steps[str(nxt)]['action']}).")
            else:
                lines.append(f"• Step {curr['step_number']} ({curr['action']}) is the final step.")
        return "\n".join(lines)

    def answer(self, question):
        if not self.knowledge:
            raise RuntimeError("Knowledge graph not loaded.")

        question_text = self._normalize_question(question)

        # Full sequence query
        if any(keyword in question_text for keyword in ["which step comes after what", "comes after what", "order of steps", "sequence of steps", "explain procedure"]):
            return self._explain_sequence()

        if any(keyword in question_text for keyword in ["title", "poster", "procedure name"]):
            return self.knowledge.get("title", "Unknown title.")

        if any(keyword in question_text for keyword in ["how many", "total steps", "number of steps", "steps are there"]):
            total_steps = self.knowledge.get("metadata", {}).get("total_steps", len(self.knowledge.get("steps", {})))
            return f"There are {total_steps} steps."

        if any(keyword in question_text for keyword in ["all steps", "show steps", "list steps", "display steps"]):
            return self._list_all_steps()

        if "first step" in question_text or "where do i start" in question_text:
            start_step = self.knowledge.get("metadata", {}).get("start_step")
            if start_step is None and self.knowledge.get("steps"):
                start_step = sorted(self.knowledge["steps"].keys(), key=lambda x: int(x) if x.isdigit() else 999)[0]
            if start_step is None:
                return "No first step is available."
            step = self.knowledge["steps"].get(str(start_step), {})
            return self._format_step(start_step, step.get("action", ""))

        if "last step" in question_text or "final step" in question_text:
            end_step = self.knowledge.get("metadata", {}).get("end_step")
            if end_step is None and self.knowledge.get("steps"):
                end_step = sorted(self.knowledge["steps"].keys(), key=lambda x: int(x) if x.isdigit() else 999)[-1]
            if end_step is None:
                return "No last step is available."
            step = self.knowledge["steps"].get(str(end_step), {})
            return self._format_step(end_step, step.get("action", ""))

        requested_step = self._choose_step(question_text)

        # Check action match if no step number in question
        if not requested_step:
            match_action = re.search(r"(?:after|before)\s+([a-zA-Z]+)", question_text)
            if match_action:
                act = match_action.group(1).strip()
                requested_step = self._find_step_by_action(act)

        # Default 'what is the next step'
        if not requested_step and ("next step" in question_text or "what is next" in question_text):
            first_key = sorted(self.knowledge.get("steps", {}).keys(), key=lambda x: int(x) if x.isdigit() else 999)[0]
            step1 = self.knowledge["steps"].get(first_key, {})
            nxt_key = step1.get("next")
            if nxt_key and str(nxt_key) in self.knowledge["steps"]:
                nxt = self.knowledge["steps"][str(nxt_key)]
                return f"The next step after Step {first_key} ({step1.get('action')}) is Step {nxt_key}: {nxt.get('action')}."
            return self._format_step(first_key, step1.get("action", ""))

        if requested_step:
            return self._answer_step_specific(question_text, requested_step)

        return (
            "Sorry, I couldn't understand your question. "
            "Try asking 'What is the next step?', 'Which step comes after what?', or asking about a specific step."
        )

    def _answer_step_specific(self, question_text, step_number):
        step = self.knowledge["steps"].get(step_number)
        if not step:
            return f"Step {step_number} does not exist."

        if any(keyword in question_text for keyword in ["previous", "before"]):
            previous_step = step.get("previous")
            if previous_step is None:
                return f"Step {step_number} ({step.get('action', '')}) is the first step."
            prev = self.knowledge["steps"].get(str(previous_step), {})
            return f"The step before Step {step_number} ({step.get('action', '')}) is Step {previous_step}: {prev.get('action', '')}."

        if any(keyword in question_text for keyword in ["next", "after"]):
            next_step = step.get("next")
            if next_step is None:
                return f"Step {step_number} ({step.get('action', '')}) is the last step."
            nxt = self.knowledge["steps"].get(str(next_step), {})
            return f"The next step after Step {step_number} ({step.get('action', '')}) is Step {next_step}: {nxt.get('action', '')}."

        return self._format_step(step_number, step.get("action", ""))
