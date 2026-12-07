"""Заміри обчислювальної вартості методів.

Кожен метод на кожному обсязі запускається в окремому процесі, щоб пікова пам'ять не накопичувалась
між замірами. Усі методи отримують ті самі нормалізовані нерозмічені пости (вибірки з фіксованим seed).

Частини вартості:
    representation  - перетворити кожен пост на вектор / відбиток / ембединг (усі обсяги);
    all_pairs       - порівняти кожен пост з кожним (до 10k постів, далі росте квадратично);
    lsh             - знайти пари-кандидати через MinHash LSH (усі обсяги).

Обсяги до 5000 постів проганяються 3 рази (беремо медіану часу), більші - 1 раз.
Результати дописуються в results/cost.csv; вже виміряне пропускається, тож запуск можна перервати й продовжити.

Запуск з кореня репозиторію:
    python3 methods/measure_cost.py
    python3 methods/measure_cost.py --methods tfidf_word minhash
"""
import argparse
import csv
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from evaluation import normalize_text
from methods_config import (BATCH_SIZE, BGE_M3_MODEL, E5_MODEL, LSH_THRESHOLD, MAX_SEQ_LENGTH, MINHASH_PERMUTATIONS,
                            MINILM_MODEL, RESULTS_DIR, SEED, TFIDF_VARIANTS, UNLABELED_PATH, UNLABELED_TEXT_COLUMN)

COST_PATH = Path(RESULTS_DIR) / "cost.csv"
SIZES = [1000, 5000, 10000, None]
ALL_PAIRS_MAX = 10000
REPEAT_UP_TO = 5000
REPEATS = 3
BLOCK = 500
SEMANTIC_MODELS = {"minilm": MINILM_MODEL, "e5_base": E5_MODEL, "bge_m3": BGE_M3_MODEL}
METHODS = [*TFIDF_VARIANTS, "minhash", *SEMANTIC_MODELS]
COLUMNS = ["method", "part", "n_posts", "seconds", "seconds_per_1000", "peak_memory_mb", "gpu_memory_mb",
           "device", "repeats", "n_candidates"]


def load_posts(n: int | None) -> list[str]:
    with open(UNLABELED_PATH, encoding="utf-8-sig") as file:
        texts = [normalize_text(row[UNLABELED_TEXT_COLUMN]) for row in csv.DictReader(file)]
    texts = [text for text in texts if text]
    order = np.random.default_rng(SEED).permutation(len(texts))
    texts = [texts[index] for index in order]
    return texts if n is None else texts[:n]


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def timed(function, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def load_model(method: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(SEMANTIC_MODELS[method])
    model.max_seq_length = MAX_SEQ_LENGTH
    return model


def encode(model, method: str, texts: list[str]) -> np.ndarray:
    if method == "e5_base":
        texts = ["query: " + text for text in texts]
    return model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False)


def gpu_memory_mb() -> float | None:
    try:
        import torch

        if torch.backends.mps.is_available():
            return torch.mps.driver_allocated_memory() / 1e6
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e6
    except ImportError:
        pass
    return None


def minhash_signatures(texts: list[str]) -> list:
    from lexical import minhash

    return [minhash(text) for text in texts]


def all_pairs_sparse(matrix) -> int:
    above = 0
    for start in range(0, matrix.shape[0], BLOCK):
        block = (matrix[start:start + BLOCK] @ matrix.T).toarray()
        above += int((block > 0.5).sum())
    return above


def all_pairs_dense(matrix: np.ndarray) -> int:
    above = 0
    for start in range(0, matrix.shape[0], BLOCK):
        above += int((matrix[start:start + BLOCK] @ matrix.T > 0.5).sum())
    return above


def all_pairs_minhash(hashes: np.ndarray) -> int:
    above = 0
    for start in range(0, hashes.shape[0], 50):
        similarity = (hashes[start:start + 50, None, :] == hashes[None, :, :]).mean(axis=2)
        above += int((similarity > 0.5).sum())
    return above


def lsh_candidates(signatures: list) -> int:
    from datasketch import MinHashLSH

    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=MINHASH_PERMUTATIONS)
    for index, signature in enumerate(signatures):
        lsh.insert(index, signature)
    pairs = {tuple(sorted((index, other))) for index, signature in enumerate(signatures)
             for other in lsh.query(signature) if other != index}
    return len(pairs)


def measure(method: str, part: str, n: int | None) -> dict:
    texts = load_posts(n)
    repeats = REPEATS if len(texts) <= REPEAT_UP_TO else 1
    device, candidates = "cpu", None

    if method in TFIDF_VARIANTS:
        from sklearn.feature_extraction.text import TfidfVectorizer

        analyzer, ngram_range = TFIDF_VARIANTS[method]
        make = lambda: TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range).fit_transform(texts)
        if part == "representation":
            seconds = timed(make, repeats)
        else:
            matrix = make()
            seconds = timed(lambda: all_pairs_sparse(matrix), repeats)

    elif method == "minhash":
        if part == "representation":
            seconds = timed(lambda: minhash_signatures(texts), repeats)
        else:
            signatures = minhash_signatures(texts)
            if part == "all_pairs":
                hashes = np.array([signature.hashvalues for signature in signatures])
                seconds = timed(lambda: all_pairs_minhash(hashes), repeats)
            else:
                seconds = timed(lambda: lsh_candidates(signatures), repeats)
                candidates = lsh_candidates(signatures)

    else:
        model = load_model(method)
        device = str(model.device)
        encode(model, method, texts[:BATCH_SIZE])
        if part == "representation":
            seconds = timed(lambda: encode(model, method, texts), repeats)
        else:
            embeddings = encode(model, method, texts)
            seconds = timed(lambda: all_pairs_dense(embeddings), repeats)

    gpu = gpu_memory_mb() if method in SEMANTIC_MODELS else None
    return {
        "method": method, "part": part, "n_posts": len(texts),
        "seconds": round(seconds, 4), "seconds_per_1000": round(seconds / len(texts) * 1000, 4),
        "peak_memory_mb": round(peak_memory_mb(), 1),
        "gpu_memory_mb": None if gpu is None else round(gpu, 1),
        "device": device, "repeats": repeats, "n_candidates": candidates,
    }


def planned_runs(methods: list[str], sizes: list[int | None]) -> list[tuple[str, str, int | None]]:
    runs = []
    for method in methods:
        for n in sizes:
            runs.append((method, "representation", n))
            if n is not None and n <= ALL_PAIRS_MAX:
                runs.append((method, "all_pairs", n))
            if method == "minhash":
                runs.append((method, "lsh", n))
    return runs


def already_measured() -> set[tuple[str, str, str]]:
    if not COST_PATH.exists():
        return set()
    with open(COST_PATH, encoding="utf-8") as file:
        return {(row["method"], row["part"], row["size"]) for row in csv.DictReader(file)}


def append_row(row: dict, size_label: str) -> None:
    new_file = not COST_PATH.exists()
    COST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(COST_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["size", *COLUMNS])
        if new_file:
            writer.writeheader()
        writer.writerow({"size": size_label, **row})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--single", nargs=3, metavar=("METHOD", "PART", "SIZE"))
    args = parser.parse_args()

    if args.single:
        method, part, size = args.single
        print(json.dumps(measure(method, part, None if size == "all" else int(size))))
        return

    done = already_measured()
    for method, part, n in planned_runs(args.methods, SIZES):
        size_label = "all" if n is None else str(n)
        if (method, part, size_label) in done:
            continue
        print(f"{method:12} {part:15} {size_label:>6} ...", end=" ", flush=True)
        result = subprocess.run([sys.executable, __file__, "--single", method, part, size_label],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print("помилка")
            print(result.stderr[-2000:])
            continue
        row = json.loads(result.stdout.strip().splitlines()[-1])
        append_row(row, size_label)
        print(f"{row['seconds']:.2f} с, {row['peak_memory_mb']:.0f} МБ")


if __name__ == "__main__":
    main()
