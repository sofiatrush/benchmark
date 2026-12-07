"""Функції каскаду: MinHash LSH відбирає пари-кандидати, другий метод рахує для них скор.

Усі функції очікують уже нормалізовані тексти (normalize_text).
"""
from contextlib import chdir
from functools import lru_cache
from pathlib import Path

import numpy as np

from evaluation import normalize_text
from lexical import load_tfidf_fit_texts, minhash, read_pairs
from methods_config import (BATCH_SIZE, BGE_M3_MODEL, E5_MODEL, MAX_SEQ_LENGTH, MINHASH_PERMUTATIONS, MINILM_MODEL,
                            PAIRS_PATH, TFIDF_VARIANTS)

REPO_ROOT = Path(__file__).resolve().parent.parent
SEMANTIC_MODELS = {"minilm": MINILM_MODEL, "e5_base": E5_MODEL, "bge_m3": BGE_M3_MODEL}


def signatures(texts: list[str]) -> list:
    return [minhash(text) for text in texts]


def lsh_pairs(text_signatures: list, threshold: float) -> set[tuple[int, int]]:
    from datasketch import MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=MINHASH_PERMUTATIONS)
    for index, signature in enumerate(text_signatures):
        lsh.insert(index, signature)
    return {tuple(sorted((index, other))) for index, signature in enumerate(text_signatures)
            for other in lsh.query(signature) if other != index}


@lru_cache(maxsize=None)
def tfidf_vectorizer(method: str):
    from sklearn.feature_extraction.text import TfidfVectorizer

    analyzer, ngram_range = TFIDF_VARIANTS[method]
    with chdir(REPO_ROOT):
        fit_texts = [normalize_text(text) for text in load_tfidf_fit_texts(read_pairs(Path(PAIRS_PATH)))]
    return TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range).fit(fit_texts)


@lru_cache(maxsize=None)
def semantic_model(method: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(SEMANTIC_MODELS[method])
    model.max_seq_length = MAX_SEQ_LENGTH
    return model


def pair_scores(method: str, texts_a: list[str], texts_b: list[str]) -> np.ndarray:
    if method in TFIDF_VARIANTS:
        vectorizer = tfidf_vectorizer(method)
        return np.asarray(vectorizer.transform(texts_a).multiply(vectorizer.transform(texts_b)).sum(axis=1)).ravel()

    if method == "minhash":
        return np.array([minhash(a).jaccard(minhash(b)) for a, b in zip(texts_a, texts_b)])

    unique = sorted(set(texts_a) | set(texts_b))
    position = {text: index for index, text in enumerate(unique)}
    model_input = ["query: " + text for text in unique] if method == "e5_base" else unique
    vectors = semantic_model(method).encode(model_input, batch_size=BATCH_SIZE, normalize_embeddings=True,
                                            show_progress_bar=True)
    rows_a = vectors[[position[text] for text in texts_a]]
    rows_b = vectors[[position[text] for text in texts_b]]
    return np.sum(rows_a * rows_b, axis=1)


def connected_groups(n_items: int, edges) -> np.ndarray:
    parent = list(range(n_items))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in edges:
        parent[find(a)] = find(b)
    roots = [find(index) for index in range(n_items)]
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids
