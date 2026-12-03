"""
=========================================================
ProcedureVQA
Semantic Similarity Utility
=========================================================
Computes cosine similarity between texts.
=========================================================
"""

from models.embedding_model import get_embedding_model
from sentence_transformers.util import cos_sim

def compute_similarity(sentence1, sentence2):
    model = get_embedding_model()
    emb1 = model.encode(sentence1, convert_to_tensor=True)
    emb2 = model.encode(sentence2, convert_to_tensor=True)
    return cos_sim(emb1, emb2).item()
