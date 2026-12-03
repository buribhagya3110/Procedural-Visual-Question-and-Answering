"""
=========================================================
ProcedureVQA
Shared Embedding Model Loader
=========================================================
Loads and caches the SentenceTransformer embedding model.
=========================================================
"""

from sentence_transformers import SentenceTransformer

_model_instance = None

def get_embedding_model(model_name="all-MiniLM-L6-v2"):
    global _model_instance
    if _model_instance is None:
        print(f"Loading SentenceTransformer: {model_name}...")
        try:
            _model_instance = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            _model_instance = SentenceTransformer(model_name)
        print("✓ SentenceTransformer Loaded Successfully")
    return _model_instance
