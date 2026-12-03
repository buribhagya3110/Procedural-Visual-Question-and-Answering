"""
=========================================================
ProcedureVQA
Question Classifier
=========================================================
Classifies user queries into procedural, sequential, or
visual question types, extracting step numbers and
referenced actions/user information.
=========================================================
"""

import re


class QuestionClassifier:
    def __init__(self):
        self.categories = {
            "SEQUENCE": [
                "which step comes after what",
                "comes after what",
                "step after what",
                "sequence of steps",
                "order of steps",
                "all steps",
                "show all steps",
                "list steps",
                "entire procedure",
                "full procedure",
                "what steps are in",
                "describe procedure",
                "explain procedure",
            ],
            "FIRST": [
                "first step",
                "starting step",
                "initial step",
                "where do i start",
                "what to do first",
                "how to start",
                "beginning step",
            ],
            "LAST": [
                "last step",
                "final step",
                "ending step",
                "concluding step",
                "how to finish",
                "what to do last",
                "end step",
            ],
            "STEP": [
                "what is step",
                "show step",
                "describe step",
                "tell me about step",
                "step number",
            ],
            "NEXT": [
                "next step",
                "comes after",
                "after step",
                "what should i do after",
                "what to do after",
                "subsequent step",
                "following step",
                "what comes next",
                "what is next",
            ],
            "PREVIOUS": [
                "previous step",
                "comes before",
                "before step",
                "what should i do before",
                "what to do before",
                "prior step",
                "preceding step",
            ],
            "COUNT": [
                "how many steps",
                "number of steps",
                "total steps",
                "how many stages",
            ],
            "TITLE": [
                "title",
                "procedure name",
                "what is this procedure",
                "what is this poster",
                "name of this poster",
            ],
            "WARNING": [
                "warning",
                "caution",
                "danger",
                "hazard",
                "alert",
            ],
            "NOTE": [
                "note",
                "tip",
                "important",
                "recommendation",
            ],
        }

    def preprocess(self, question):
        clean = question.lower().strip()
        clean = re.sub(r"[^\w\s]", " ", clean)
        return " ".join(clean.split())

    def extract_step_number(self, question):
        """
        Extract step number from question, e.g.:
        'What is Step 3?' -> 3
        'What comes after 2?' -> 2
        """
        q = question.lower()
        match = re.search(r"step\s*(\d+)", q)
        if match:
            return int(match.group(1))

        # Check for standalone numbers following after/before/step
        match_num = re.search(r"(?:after|before|step)\s*(\d+)", q)
        if match_num:
            return int(match_num.group(1))

        # Word numbers
        word_nums = {
            "one": 1, "first": 1, "two": 2, "second": 2,
            "three": 3, "third": 3, "four": 4, "fourth": 4,
            "five": 5, "fifth": 5, "six": 6, "sixth": 6,
            "seven": 7, "seventh": 7, "eight": 8, "eighth": 8,
        }
        for word, val in word_nums.items():
            if re.search(rf"\bstep\s+{word}\b", q) or re.search(rf"\bafter\s+{word}\b", q):
                return val

        return None

    def extract_referenced_action(self, question):
        """
        Extracts user information / referenced action from questions like:
        'What is the next step after washing?' -> 'washing'
        'What comes after cut?' -> 'cut'
        'What should I do after cooking?' -> 'cooking'
        'What comes before serve?' -> 'serve'
        """
        q = question.lower().strip()

        # Check for phrases after 'after'
        after_match = re.search(r"(?:after|following)\s+([a-zA-Z\s]+?)(?:\?|$|\.|\,)", q)
        if after_match:
            action = after_match.group(1).strip()
            # filter out 'step X'
            action = re.sub(r"^step\s*\d*\s*", "", action).strip()
            if action and action not in ["what", "that", "this"]:
                return action

        # Check for phrases after 'before'
        before_match = re.search(r"(?:before|prior to)\s+([a-zA-Z\s]+?)(?:\?|$|\.|\,)", q)
        if before_match:
            action = before_match.group(1).strip()
            action = re.sub(r"^step\s*\d*\s*", "", action).strip()
            if action and action not in ["what", "that", "this"]:
                return action

        # Common procedural action verbs check
        common_actions = [
            "wash", "washing", "cut", "cutting", "cook", "cooking", "serve", "serving",
            "mix", "mixing", "pour", "pouring", "rinse", "rinsing", "bake", "baking",
            "heat", "heating", "soap", "clean", "cleaning", "dry", "drying", "sanitize",
            "wear mask", "mask", "gloves", "compressions", "cpr", "ticket"
        ]
        for act in common_actions:
            if re.search(rf"\b{act}\b", q):
                return act

        return None

    def classify(self, question):
        original_question = question
        preprocessed = self.preprocess(question)
        step_number = self.extract_step_number(original_question)
        referenced_action = self.extract_referenced_action(original_question)

        # Check patterns
        for category, patterns in self.categories.items():
            for pattern in patterns:
                if pattern in preprocessed:
                    return {
                        "category": category,
                        "step_number": step_number,
                        "referenced_action": referenced_action,
                        "question": original_question,
                    }

        # Fallback: if 'after' is in question, likely NEXT
        if "after" in preprocessed:
            return {
                "category": "NEXT",
                "step_number": step_number,
                "referenced_action": referenced_action,
                "question": original_question,
            }

        # Fallback: if 'before' is in question, likely PREVIOUS
        if "before" in preprocessed:
            return {
                "category": "PREVIOUS",
                "step_number": step_number,
                "referenced_action": referenced_action,
                "question": original_question,
            }

        return {
            "category": "UNKNOWN",
            "step_number": step_number,
            "referenced_action": referenced_action,
            "question": original_question,
        }