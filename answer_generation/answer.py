"""
Final Answer Generation Module
------------------------------
Combines OCR, Procedural Reasoning and BLIP
to generate the best answer.
"""

import re

from models.blip_vqa import ask_blip


class AnswerGenerator:

    def __init__(self):
        pass

    # ----------------------------------------------------
    # Step Question
    # ----------------------------------------------------

    def get_step(self, procedure, number):

        if number in procedure:
            return procedure[number]

        return "Step not found."

    # ----------------------------------------------------
    # Next Step
    # ----------------------------------------------------

    def next_step(self, procedure, question):

        question = question.lower()

        # Example:
        # What happens after registration?

        for step, text in procedure.items():

            if text.lower() in question:

                if step + 1 in procedure:
                    return procedure[step + 1]

                return "This is the final step."

        return ""

    # ----------------------------------------------------
    # Previous Step
    # ----------------------------------------------------

    def previous_step(self, procedure, question):

        question = question.lower()

        for step, text in procedure.items():

            if text.lower() in question:

                if step - 1 in procedure:
                    return procedure[step - 1]

                return "This is the first step."

        return ""

    # ----------------------------------------------------
    # Count Steps
    # ----------------------------------------------------

    def count_steps(self, procedure):

        return f"There are {len(procedure)} steps."

    # ----------------------------------------------------
    # Final Step
    # ----------------------------------------------------

    def final_step(self, procedure):

        if len(procedure) == 0:
            return "No steps found."

        return procedure[max(procedure.keys())]

    # ----------------------------------------------------
    # First Step
    # ----------------------------------------------------

    def first_step(self, procedure):

        if len(procedure) == 0:
            return "No steps found."

        return procedure[min(procedure.keys())]

    # ----------------------------------------------------
    # Summary
    # ----------------------------------------------------

    def summary(self, procedure):

        summary = ""

        for k in sorted(procedure.keys()):

            summary += f"Step {k}: {procedure[k]}\n"

        return summary

    # ----------------------------------------------------
    # Main Answer Function
    # ----------------------------------------------------

    def answer(self,
               image_path,
               question,
               procedure):

        q = question.lower()

        # -----------------------------------------
        # Step Number
        # -----------------------------------------

        match = re.search(r"step\s*(\d+)", q)

        if match:

            number = int(match.group(1))

            return self.get_step(
                procedure,
                number
            )

        # -----------------------------------------
        # Next Step
        # -----------------------------------------

        if "after" in q:

            ans = self.next_step(
                procedure,
                q
            )

            if ans != "":
                return ans

        # -----------------------------------------
        # Previous Step
        # -----------------------------------------

        if "before" in q:

            ans = self.previous_step(
                procedure,
                q
            )

            if ans != "":
                return ans

        # -----------------------------------------
        # Count Steps
        # -----------------------------------------

        if "how many" in q and "step" in q:

            return self.count_steps(
                procedure
            )

        # -----------------------------------------
        # Final Step
        # -----------------------------------------

        if "final step" in q or "last step" in q:

            return self.final_step(
                procedure
            )

        # -----------------------------------------
        # First Step
        # -----------------------------------------

        if "first step" in q:

            return self.first_step(
                procedure
            )

        # -----------------------------------------
        # Summary
        # -----------------------------------------

        if "summary" in q or "summarize" in q:

            return self.summary(
                procedure
            )

        # -----------------------------------------
        # Visual Question
        # -----------------------------------------

        visual_keywords = [

            "image",

            "picture",

            "photo",

            "person",

            "object",

            "icon",

            "symbol",

            "logo",

            "machine",

            "evm",

            "ballot",

            "passport"

        ]

        if any(word in q for word in visual_keywords):

            return ask_blip(
                image_path,
                question
            )

        # -----------------------------------------
        # Semantic Search
        # -----------------------------------------

        for step in procedure.values():

            if step.lower() in q:

                return step

        return "Sorry, I couldn't find the answer in this poster."


# -----------------------------------------------------
# Testing
# -----------------------------------------------------

if __name__ == "__main__":

    procedure = {

        1: "Register",

        2: "Upload Documents",

        3: "Verify Identity",

        4: "Pay Fee",

        5: "Visit Passport Office"

    }

    generator = AnswerGenerator()

    image = input("Image Path : ")

    while True:

        question = input("\nAsk Question : ")

        if question.lower() == "exit":
            break

        answer = generator.answer(
            image,
            question,
            procedure
        )

        print("\nAnswer :")
        print(answer)