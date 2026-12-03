"""
Ask Question CLI
----------------
Command-line interface to query a saved knowledge graph from
output/knowledge and receive natural language procedural answers.
"""

import os
import sys

from answer_generation.question_answer import QuestionAnswer


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    qa = QuestionAnswer()

    print("\nProcedureVQA Question Answering")
    print("Type 'exit' to quit or 'back' to change poster.\n")

    while True:
        poster_input = input("Enter poster name or JSON filename: ").strip()
        if poster_input.lower() in ["exit", "quit"]:
            break

        poster_name = os.path.splitext(poster_input)[0]
        json_path = os.path.join(project_root, "output", "knowledge", f"{poster_name}.json")
        if not os.path.exists(json_path):
            print(f"Knowledge file not found: {json_path}")
            knowledge_folder = os.path.join(project_root, "output", "knowledge")
            if os.path.exists(knowledge_folder):
                print("Available knowledge graphs:")
                for filename in sorted(os.listdir(knowledge_folder)):
                    if filename.lower().endswith(".json"):
                        print(f" - {os.path.splitext(filename)[0]}")
            else:
                print("No knowledge graphs are available.")
            continue

        knowledge = qa.load_knowledge(json_path)
        print(f"Loaded poster: {knowledge.get('title', poster_name)}")
        print(f"Total steps: {knowledge.get('metadata', {}).get('total_steps', 0)}")

        while True:
            question = input("Question: ").strip()
            if question.lower() in ["exit", "quit"]:
                sys.exit(0)
            if question.lower() == "back":
                break
            print(qa.answer(question))
            print()


if __name__ == "__main__":
    main()