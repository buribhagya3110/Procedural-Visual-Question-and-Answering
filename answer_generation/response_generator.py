"""
=========================================================
ProcedureVQA
Response Generator Wrapper
=========================================================
Coordinates the generation of responses, invoking the AnswerGenerator
and cleaning output.
=========================================================
"""

from answer_generation.answer import AnswerGenerator
from answer_generation.formatter import clean_answer

class ResponseGenerator:
    def __init__(self):
        self.generator = AnswerGenerator()

    def generate(self, image_path, question, procedure):
        """
        Generates cleaned answers given image, question, and procedure dictionary.
        """
        raw_answer = self.generator.answer(image_path, question, procedure)
        return clean_answer(raw_answer)
