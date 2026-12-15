import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "methods"))
from lexical import lsh_candidates, minhash_scores, tfidf_scores

FIT_TEXTS = [
    "ракетний удар по києву вночі",
    "уряд ухвалив новий бюджет",
    "у львові відкрили новий парк",
    "зеленський зустрівся з партнерами",
]


def test_tfidf_same_and_different():
    same, different = tfidf_scores(
        FIT_TEXTS,
        ["уряд ухвалив новий бюджет", "уряд ухвалив новий бюджет"],
        ["уряд ухвалив новий бюджет", "у львові відкрили парк"],
        analyzer="char_wb", ngram_range=(4, 4),
    )
    assert abs(same - 1.0) < 1e-6
    assert different < 0.3


def test_minhash_same_and_different():
    same, different = minhash_scores(
        ["ракетний удар по києву вночі", "ракетний удар по києву вночі"],
        ["ракетний удар по києву вночі", "у львові відкрили новий парк"],
    )
    assert same == 1.0
    assert different < 0.2


def test_lsh_finds_copy():
    candidates = lsh_candidates([
        "ракетний удар по києву вночі, є постраждалі",
        "у львові відкрили новий парк для дітей",
        "ракетний удар по києву вночі, є постраждалі!",
    ])
    assert (0, 2) in candidates
    assert (0, 1) not in candidates
