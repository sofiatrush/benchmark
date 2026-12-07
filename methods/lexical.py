import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from datasketch import MinHash, MinHashLSH

import random
from evaluation import normalize_text

from methods_config import (OUTPUT_PATH, PAIRS_PATH, TFIDF_VARIANTS, MINHASH_NGRAM, MINHASH_PERMUTATIONS,
                            SEED, LSH_THRESHOLD, UNLABELED_PATH, UNLABELED_TEXT_COLUMN, TFIDF_FIT_SIZE)


def read_pairs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def load_tfidf_fit_texts(pairs: list[dict]) -> list[str]:
    pair_texts = {normalize_text(pair[key]) for pair in pairs for key in ("text_a", "text_b")}
    with open(UNLABELED_PATH, encoding="utf-8-sig") as file:
        texts = [row[UNLABELED_TEXT_COLUMN] for row in csv.DictReader(file)]
    texts = [text for text in texts if text and text.strip() and normalize_text(text) not in pair_texts]
    random.Random(SEED).shuffle(texts)
    return texts[:TFIDF_FIT_SIZE]


def tfidf_scores(fit_texts: list[str], texts_a: list[str], texts_b: list[str],
                 analyzer: str, ngram_range: tuple[int, int]) -> list[float]:
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    vectorizer.fit(fit_texts)
    vectors_a = vectorizer.transform(texts_a)
    vectors_b = vectorizer.transform(texts_b)
    return np.asarray(vectors_a.multiply(vectors_b).sum(axis=1)).ravel().tolist()


def shingles(text: str) -> set[str]:
    text = text.lower()
    return {text[start:start + MINHASH_NGRAM] for start in range(max(len(text) - MINHASH_NGRAM + 1, 1))}


def minhash(text: str) -> MinHash:
    signature = MinHash(num_perm=MINHASH_PERMUTATIONS, seed=SEED)
    for shingle in shingles(text):
        signature.update(shingle.encode("utf-8"))
    return signature


def minhash_scores(texts_a: list[str], texts_b: list[str]) -> list[float]:
    return [minhash(text_a).jaccard(minhash(text_b)) for text_a, text_b in zip(texts_a, texts_b)]

def lsh_candidates(texts: list[str]) -> set[tuple[int, int]]:
    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=MINHASH_PERMUTATIONS)
    signatures = [minhash(text) for text in texts]
    for index, signature in enumerate(signatures):
        lsh.insert(index, signature)
    return {tuple(sorted((index, other))) for index, signature in enumerate(signatures)
            for other in lsh.query(signature) if other != index}


def write_scores(pair_ids: list[str], scores: dict[str, list[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["pair_id", *scores])
        for index, pair_id in enumerate(pair_ids):
            writer.writerow([pair_id, *(round(values[index], 4) for values in scores.values())])


def main() -> None:
    pairs = read_pairs(Path(PAIRS_PATH))
    texts_a = [pair["text_a"] for pair in pairs]
    texts_b = [pair["text_b"] for pair in pairs]
    fit_texts = load_tfidf_fit_texts(pairs)
    scores = {name: tfidf_scores(fit_texts, texts_a, texts_b, analyzer, ngram_range)
              for name, (analyzer, ngram_range) in TFIDF_VARIANTS.items()}
    scores["minhash"] = minhash_scores(texts_a, texts_b)
    write_scores([pair["pair_id"] for pair in pairs], scores, Path(OUTPUT_PATH))
    print("пар:", len(pairs), " результат:", OUTPUT_PATH)


if __name__ == "__main__":
    main()