# =========================================
# plagiarism_detector.py (Improved Version)
# Reliable plagiarism detection using:
# TF-IDF Cosine + Char 5-gram Jaccard + Transformer (optional)
# =========================================

import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Try importing transformers (optional)
try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# -------------------------
# 1) Text Preprocessing
# -------------------------
def preprocess(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------
# 2) TF-IDF Cosine Similarity
# -------------------------
def tfidf_cosine(a: str, b: str) -> float:
    vect = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vect.fit_transform([preprocess(a), preprocess(b)])
    return float(cosine_similarity(X[0], X[1])[0, 0])


# -------------------------
# 3) Character-level Jaccard Similarity
# -------------------------
def char_ngrams(s: str, n: int = 5):
    s = preprocess(s)
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard_char_ngrams(a: str, b: str, n: int = 5) -> float:
    A, B = char_ngrams(a, n), char_ngrams(b, n)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


# -------------------------
# 4) Transformer-based Similarity (optional)
# -------------------------
class TransformerSimilarity:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("Torch/transformers not available in the environment.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_embedding(self, text: str):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask_expanded, 1)
        summed_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        mean_pooled = summed / summed_mask
        return mean_pooled.cpu().numpy()

    def similarity(self, text1: str, text2: str) -> float:
        emb1, emb2 = self.get_embedding(text1), self.get_embedding(text2)
        return float(cosine_similarity(emb1, emb2)[0, 0])


# -------------------------
# 5) Combined Similarity
# -------------------------
def combined_similarity(a: str, b: str, transformer_model=None):
    cos = tfidf_cosine(a, b)
    jac = jaccard_char_ngrams(a, b)
    transformer_sim = 0.0

    if transformer_model:
        try:
            transformer_sim = transformer_model.similarity(a, b)
        except Exception:
            transformer_sim = 0.0

    # Weighted average
    if transformer_model:
        score = 0.4 * cos + 0.2 * jac + 0.4 * transformer_sim
    else:
        score = 0.6 * cos + 0.4 * jac

    return {
        "tfidf_cosine": cos,
        "char_jaccard": jac,
        "transformer_similarity": transformer_sim,
        "combined_score": score
    }


# -------------------------
# 6) Plagiarism Detector Class
# -------------------------
class PlagiarismDetector:
    def __init__(self, enable_transformer: bool = True):
        self.threshold = 0.50  # Adjusted for better sensitivity
        self.transformer_model = None
        # if enable_transformer and TORCH_AVAILABLE:
        #     try:
        self.transformer_model = TransformerSimilarity()
            # except Exception:
            #     self.transformer_model = None

    def detect_single_pair(self, text1: str, text2: str):
        sims = combined_similarity(text1, text2, self.transformer_model)
        score = sims["combined_score"]
        is_plag = score >= self.threshold

        level = "High" if score > 0.8 else "Medium" if score > 0.6 else "Low"

        message = (
            "High probability of direct plagiarism."
            if score > 0.8
            else "Possible paraphrasing or partial plagiarism."
            if score > 0.6
            else "No significant plagiarism detected."
        )

        return {
            "is_plagiarized": bool(is_plag),
            "confidence": float(score),
            "similarity_breakdown": sims,
            "level": level,
            "message": message
        }
