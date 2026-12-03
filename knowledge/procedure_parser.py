"""
=========================================================
Procedure Parser
Part A
---------------------------------------------------------
Converts OCR + Reading Order into a structured procedure
=========================================================
"""

import re


class ProcedureParser:

    def __init__(self):

        self.title = ""

        self.steps = []

        self.notes = []

        self.warnings = []

        self.images = []

        self.metadata = {}

    # -----------------------------------------------------

    def is_title(self, text):

        """
        Detect title
        """

        text = text.strip()

        if len(text) < 5:
            return False

        if re.match(r"^\d+", text):
            return False

        keywords = [

            "how to",

            "procedure",

            "process",

            "steps",

            "workflow"

        ]

        lower = text.lower()

        for k in keywords:

            if k in lower:

                return True

        return False

    # -----------------------------------------------------

    def is_step(self, text):

        text = text.strip()

        if re.match(r"^\d+", text):

            return True

        if text.lower().startswith("step"):

            return True

        return False

    # -----------------------------------------------------

    def is_warning(self, text):

        lower = text.lower()

        warning_words = [

            "warning",

            "caution",

            "danger",

            "risk",

            "alert"

        ]

        for word in warning_words:

            if word in lower:

                return True

        return False

    # -----------------------------------------------------

    def is_note(self, text):

        lower = text.lower()

        note_words = [

            "note",

            "remember",

            "important",

            "tip"

        ]

        for word in note_words:

            if word in lower:

                return True

        return False

    # -----------------------------------------------------

    def parse(self, ordered_text):

        """
        ordered_text

        output from ReadingOrder module
        """

        for item in ordered_text:

            text = item["text"].strip()

            # ---------------- TITLE ----------------

            if self.title == "" and self.is_title(text):

                self.title = text

                continue

            # ---------------- STEP ----------------

            if self.is_step(text):

                self.steps.append({

                    "step_text": text,

                    "box": item["box"],

                    "confidence": item["confidence"]

                })

                continue

            # ---------------- WARNING ----------------

            if self.is_warning(text):

                self.warnings.append(text)

                continue

            # ---------------- NOTE ----------------

            if self.is_note(text):

                self.notes.append(text)

                continue

        self.metadata = {

            "total_steps": len(self.steps),

            "total_notes": len(self.notes),

            "total_warnings": len(self.warnings)

        }

        return {

            "title": self.title,

            "steps": self.steps,

            "warnings": self.warnings,

            "notes": self.notes,

            "metadata": self.metadata

        }


# ---------------------------------------------------------

if __name__ == "__main__":

    sample = [

        {

            "text":"How To Make Tea",

            "confidence":0.99,

            "box":[[0,0],[1,0],[1,1],[0,1]]

        },

        {

            "text":"1 Boil Water",

            "confidence":0.99,

            "box":[[0,0],[1,0],[1,1],[0,1]]

        },

        {

            "text":"2 Add Tea",

            "confidence":0.99,

            "box":[[0,0],[1,0],[1,1],[0,1]]

        },

        {

            "text":"Warning : Hot Water",

            "confidence":0.95,

            "box":[[0,0],[1,0],[1,1],[0,1]]

        }

    ]

    parser = ProcedureParser()

    result = parser.parse(sample)

    from pprint import pprint

    pprint(result)