import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "methods"))
from evaluation import class_metrics, make_groups, normalize_text, predict, split_by_groups


def test_normalize_text():
    assert normalize_text("Привіт, СВІТ! 🔥 https://t.me/news") == "привіт світ"
    assert normalize_text("Об'єкт   і  обʼєкт") == "обєкт і обєкт"


def test_predict():
    predicted = predict(np.array([0.1, 0.5, 0.95]), low=0.3, high=0.9)
    assert predicted.tolist() == ["diff", "near-dup", "dup"]


def test_class_metrics_perfect():
    labels = np.array(["diff", "near-dup", "dup", "near-dup"])
    metrics = class_metrics(labels, labels)
    assert metrics["macro_f1"] == 1.0
    assert metrics["near_dup_f1"] == 1.0
    assert metrics["dup_f1"] == 1.0


def test_class_metrics_near_dup():
    labels = np.array(["near-dup", "near-dup", "diff", "diff"])
    predicted = np.array(["near-dup", "diff", "near-dup", "diff"])
    metrics = class_metrics(labels, predicted)
    assert metrics["near_dup_precision"] == 0.5
    assert metrics["near_dup_recall"] == 0.5


def test_make_groups_chain():
    pairs = pd.DataFrame({
        "text_a": ["текст один", "Текст два!", "текст чотири"],
        "text_b": ["текст два", "текст три", "текст п'ять"],
    })
    groups = make_groups(pairs)
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_split_without_leakage():
    texts = [f"новина номер {index}" for index in range(60)]
    pairs = pd.DataFrame({
        "text_a": texts,
        "text_b": texts[1:] + texts[:1],
        "label": ["diff", "near-dup", "dup"] * 20,
    })
    pairs.loc[30:, "text_b"] = [f"інша новина {index}" for index in range(30)]
    groups = make_groups(pairs)
    val_idx, test_idx = split_by_groups(pairs["label"].to_numpy(), groups)
    val_texts = set(pairs.loc[val_idx, "text_a"]) | set(pairs.loc[val_idx, "text_b"])
    test_texts = set(pairs.loc[test_idx, "text_a"]) | set(pairs.loc[test_idx, "text_b"])
    assert len(val_idx) + len(test_idx) == len(pairs)
    assert not val_texts & test_texts
