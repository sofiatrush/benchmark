"""Спільні функції для оцінювання: групи, поділ, пороги, метрики.

Ноутбуки імпортують звідси, щоб у всіх була однакова логіка.
"""
import re
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from methods_config import SEED, N_FOLDS, N_THRESHOLDS

CLASSES = ["diff", "near-dup", "dup"]

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+|t\.me/\S+")
NON_WORD_PATTERN = re.compile(r"[^\w\s]")


APOSTROPHES = "ʼ’'`"


def normalize_text(text: str) -> str:
    """Нижній регістр, без посилань, емодзі, пунктуації й апострофів, зайві пробіли стиснуті."""
    text = URL_PATTERN.sub(" ", str(text).lower())
    text = text.translate({ord(char): None for char in APOSTROPHES})
    text = NON_WORD_PATTERN.sub(" ", text)
    return " ".join(text.split())


def make_groups(pairs: pd.DataFrame) -> np.ndarray:
    """Повертає номер групи для кожної пари.

    Дві пари в одній групі, якщо мають спільний (нормалізований) текст, навіть через ланцюжок:
    пара 1 має спільний текст з парою 2, а пара 2 з парою 3 -> усі три в одній групі.
    Реалізовано через union-find (об'єднання множин).
    """
    parent = list(range(len(pairs)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_pair_with_text: dict[str, int] = {}
    texts_a = pairs["text_a"].map(normalize_text).tolist()
    texts_b = pairs["text_b"].map(normalize_text).tolist()
    for index, (text_a, text_b) in enumerate(zip(texts_a, texts_b)):
        for text in (text_a, text_b):
            if text in first_pair_with_text:
                parent[find(index)] = find(first_pair_with_text[text])
            else:
                first_pair_with_text[text] = index

    roots = [find(index) for index in range(len(pairs))]
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def split_by_groups(labels: np.ndarray, groups: np.ndarray, val_folds: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Стратифікований поділ за групами на validation і test.

    Ділимо на N_FOLDS частин (StratifiedGroupKFold) і беремо val_folds з них як validation:
    при N_FOLDS = 5 і val_folds = 2 виходить приблизно 40 / 60.
    Повертає індекси validation і test.
    """
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_of = np.empty(len(labels), dtype=int)
    for fold, (_, fold_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        fold_of[fold_idx] = fold
    val_mask = fold_of < val_folds
    return np.where(val_mask)[0], np.where(~val_mask)[0]


def group_folds(labels: np.ndarray, groups: np.ndarray):
    """Групові стратифіковані фолди для крос-валідації всередині validation."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def predict(scores: np.ndarray, low: float, high: float) -> np.ndarray:
    """score >= high -> dup, low <= score < high -> near-dup, інакше diff."""
    scores = np.asarray(scores)
    return np.where(scores >= high, "dup", np.where(scores >= low, "near-dup", "diff"))

def fit_thresholds_optuna(scores: np.ndarray, labels: np.ndarray, n_trials: int = 300) -> tuple[float, float, float]:
    import optuna
    """Те саме, що fit_thresholds, але пороги шукає Optuna. Повертає (low, high, macro_f1)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    lowest, highest = float(scores.min()), float(scores.max())

    def objective(trial: optuna.Trial) -> float:
        low = trial.suggest_float("low", lowest, highest)
        high = trial.suggest_float("high", low, highest)
        return class_metrics(labels, predict(scores, low, high))["macro_f1"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params["low"], study.best_params["high"], study.best_value


def class_metrics(labels: np.ndarray, predicted: np.ndarray) -> dict:
    """macro-F1 і P/R/F1 окремо для dup і near-dup."""
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=CLASSES, zero_division=0)
    result = {"macro_f1": float(np.mean(f1))}
    for index, name in enumerate(CLASSES):
        if name == "diff":
            continue
        key = name.replace("-", "_")
        result[f"{key}_precision"] = float(precision[index])
        result[f"{key}_recall"] = float(recall[index])
        result[f"{key}_f1"] = float(f1[index])
    return result


def confusion(labels: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """Confusion matrix як таблиця: рядки - справжні класи, колонки - передбачені."""
    return pd.DataFrame(confusion_matrix(labels, predicted, labels=CLASSES), index=CLASSES, columns=CLASSES)