"""
=========================================================
ProcedureVQA
OCR Text Grouper
---------------------------------------------------------
Groups nearby OCR text blocks into procedure steps.
=========================================================
"""

import re


class TextGrouper:

    def __init__(self):
        print("✓ Text Grouper Ready")

    def group(self, ocr_data):

        # Sort OCR blocks from top to bottom, then left to right
        ocr_data = sorted(
            ocr_data,
            key=lambda x: (
                min(p[1] for p in x["box"]),
                min(p[0] for p in x["box"])
            )
        )

        steps = []

        current_step = None

        for item in ocr_data:

            text = item["text"].strip()

            # Detect a numbered step
            match = re.match(r"^(\d+)\.?\s*(.*)", text)

            if match:

                if current_step:
                    steps.append(current_step)

                number = int(match.group(1))

                action = match.group(2).strip()

                current_step = {
                    "step_number": number,
                    "action": action
                }

            else:

                if current_step is None:
                    continue

                current_step["action"] += " " + text

        if current_step:
            steps.append(current_step)

        return steps


# =====================================================

if __name__ == "__main__":

    sample = [

        {
            "text": "1 Wash hands",
            "box": [[0,0],[0,20],[100,20],[100,0]]
        },

        {
            "text": "with soap",
            "box": [[0,25],[0,40],[100,40],[100,25]]
        },

        {
            "text": "2 Rinse",
            "box": [[0,60],[0,80],[100,80],[100,60]]
        }

    ]

    grouper = TextGrouper()

    result = grouper.group(sample)

    for step in result:

        print(step)