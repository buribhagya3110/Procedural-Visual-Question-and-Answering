"""
=========================================================
ProcedureVQA
Layout Parser
---------------------------------------------------------
Converts OCR output into ordered procedure steps.
=========================================================
"""

import re


class LayoutParser:

    def __init__(self):

        print("✓ Layout Parser Ready")

    # -------------------------------------------------

    def parse(self, ocr_result):

        if len(ocr_result) == 0:
            return []

        # ---------------------------------------------
        # Sort OCR by vertical position then horizontal
        # ---------------------------------------------

        ocr_result = sorted(

            ocr_result,

            key=lambda item: (

                min(point[1] for point in item["box"]),

                min(point[0] for point in item["box"])

            )

        )

        steps = []

        current_step = None

        # ---------------------------------------------
        # Merge OCR into steps
        # ---------------------------------------------

        for item in ocr_result:

            text = item["text"].strip()

            if text == "":
                continue

            # Detect step number

            match = re.match(r"^(\d+)[.)]?\s*(.*)", text)

            if match:

                if current_step is not None:

                    steps.append(current_step)

                number = int(match.group(1))

                action = match.group(2).strip()

                current_step = {

                    "step_number": number,

                    "action": action

                }

            else:

                if current_step is not None:

                    current_step["action"] += " " + text

        if current_step is not None:

            steps.append(current_step)

        # ---------------------------------------------
        # Remove duplicate spaces
        # ---------------------------------------------

        for step in steps:

            step["action"] = " ".join(

                step["action"].split()

            )

        return steps


# =========================================================

if __name__ == "__main__":

    sample = [

        {

            "text":"1 Wet hands",

            "box":[[10,10],[100,10],[100,40],[10,40]]

        },

        {

            "text":"with clean water",

            "box":[[20,50],[120,50],[120,80],[20,80]]

        },

        {

            "text":"2 Apply soap",

            "box":[[10,120],[120,120],[120,150],[10,150]]

        }

    ]

    parser = LayoutParser()

    result = parser.parse(sample)

    print()

    print(result)