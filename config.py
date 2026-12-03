"""
=========================================================
ProcedureVQA Configuration File
=========================================================
"""

import os
from pathlib import Path

# -------------------------------------------------------
# ROOT DIRECTORY
# -------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# -------------------------------------------------------
# PROJECT FOLDERS
# -------------------------------------------------------

DATA_DIR = BASE_DIR / "data"
POSTER_DIR = DATA_DIR / "posters"
OUTPUT_DIR = BASE_DIR / "output"

OCR_DIR = BASE_DIR / "ocr"
LAYOUT_DIR = BASE_DIR / "layout"
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
REASONING_DIR = BASE_DIR / "reasoning"
MODEL_DIR = BASE_DIR / "models"

# -------------------------------------------------------
# CREATE OUTPUT DIRECTORY
# -------------------------------------------------------

OUTPUT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------
# IMAGE SETTINGS
# -------------------------------------------------------

IMAGE_WIDTH = 1200
IMAGE_HEIGHT = 1200

SUPPORTED_FORMATS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
]

# -------------------------------------------------------
# OCR SETTINGS
# -------------------------------------------------------

OCR_LANGUAGE = "en"

OCR_CONFIDENCE = 0.50

# -------------------------------------------------------
# BLIP MODEL
# -------------------------------------------------------

BLIP_MODEL = "Salesforce/blip-vqa-base"

# -------------------------------------------------------
# EMBEDDING MODEL
# -------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# -------------------------------------------------------
# DISPLAY
# -------------------------------------------------------

LINE = "=" * 70

TITLE = "PROCEDURAL POSTER VQA"

# -------------------------------------------------------
# CHECK PROJECT
# -------------------------------------------------------

def print_config():

    print(LINE)

    print(TITLE.center(70))

    print(LINE)

    print()

    print("Project Root")

    print(BASE_DIR)

    print()

    print("Poster Folder")

    print(POSTER_DIR)

    print()

    print("Output Folder")

    print(OUTPUT_DIR)

    print()

    print("Configuration Loaded Successfully")

    print()

if __name__ == "__main__":

    print_config()