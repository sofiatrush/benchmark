"""Скори всіх методів на нормалізованому тексті (основний варіант).

Текст нормалізується так само, як визначено клас dup: нижній регістр, без посилань,
емодзі, пунктуації й апострофів. Результати: results/lexical_scores_clean.csv
і results/semantic_scores_clean.csv.

Запуск з кореня репозиторію:
    python3 methods/normalized_scores.py lexical
    python3 methods/normalized_scores.py semantic
"""
import re
import sys
from pathlib import Path

from evaluation import URL_PATTERN, normalize_text
from lexical import load_tfidf_fit_texts, minhash_scores, read_pairs, tfidf_scores, write_scores
from methods_config import PAIRS_PATH, RESULTS_DIR, TFIDF_VARIANTS

LEXICAL_CLEAN_PATH = Path(RESULTS_DIR) / "lexical_scores_clean.csv"
SEMANTIC_CLEAN_PATH = Path(RESULTS_DIR) / "semantic_scores_clean.csv"

EMOJI_PATTERN = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿■-◿"
    "←-⇿‼⁉️‍⃣]"
)


def light_clean(text: str) -> str:
    """Без посилань і емодзі, пунктуація та регістр лишаються."""
    text = URL_PATTERN.sub(" ", str(text))
    text = EMOJI_PATTERN.sub(" ", text)
    return " ".join(text.split())


def run_lexical(pairs: list[dict]) -> None:
    texts_a = [normalize_text(pair["text_a"]) for pair in pairs]
    texts_b = [normalize_text(pair["text_b"]) for pair in pairs]
    fit_texts = [normalize_text(text) for text in load_tfidf_fit_texts(pairs)]
    scores = {name: tfidf_scores(fit_texts, texts_a, texts_b, analyzer, ngram_range)
              for name, (analyzer, ngram_range) in TFIDF_VARIANTS.items()}
    scores["minhash"] = minhash_scores(texts_a, texts_b)
    write_scores([pair["pair_id"] for pair in pairs], scores, LEXICAL_CLEAN_PATH)
    print("лексичні скори:", LEXICAL_CLEAN_PATH)


def run_semantic(pairs: list[dict]) -> None:
    from semantic import bge_m3_scores, e5_scores, minilm_scores

    texts_a = [normalize_text(pair["text_a"]) for pair in pairs]
    texts_b = [normalize_text(pair["text_b"]) for pair in pairs]
    scores = {
        "minilm": minilm_scores(texts_a, texts_b),
        "e5_base": e5_scores(texts_a, texts_b),
        "bge_m3": bge_m3_scores(texts_a, texts_b),
    }
    write_scores([pair["pair_id"] for pair in pairs], scores, SEMANTIC_CLEAN_PATH)
    print("семантичні скори:", SEMANTIC_CLEAN_PATH)


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    pairs = read_pairs(Path(PAIRS_PATH))
    if part in ("lexical", "all"):
        run_lexical(pairs)
    if part in ("semantic", "all"):
        run_semantic(pairs)


if __name__ == "__main__":
    main()
