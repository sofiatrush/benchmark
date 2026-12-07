"""Формує data/unlabeled_posts.csv: усі україномовні пости датасету, яких немає в розмічених парах.

Запуск з кореня репозиторію: python3 data_preparation/build_unlabeled.py
"""
import csv
import sys
from pathlib import Path

import pandas as pd

from data import load_posts, read_records
from data_config import LABELED_PAIRS_PATH, UNLABELED_PATH

sys.path.append(str(Path(__file__).resolve().parent.parent / "methods"))
from evaluation import normalize_text  # noqa: E402


def labeled_texts(path: str) -> set[str]:
    pairs = pd.read_csv(path, encoding="utf-8-sig")
    return {normalize_text(text) for column in ("text_a", "text_b") for text in pairs[column].dropna()}


def main() -> None:
    records = read_records()
    posts = load_posts(records)

    in_pairs = labeled_texts(LABELED_PAIRS_PATH)
    kept, seen = [], set()
    removed_labeled = removed_duplicates = 0
    for post in posts:
        normalized = normalize_text(post["text"])
        if normalized in in_pairs:
            removed_labeled += 1
        elif normalized in seen:
            removed_duplicates += 1
        else:
            seen.add(normalized)
            kept.append(post)

    output = Path(UNLABELED_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["post_id", "channel", "date", "text"])
        for post in kept:
            writer.writerow([post["id"], post["channel"], post["date"], post["text"]])

    print("постів у датасеті:", len(records))
    print("після фільтра мови та довжини:", len(posts))
    print("видалено як такі, що є в парах:", removed_labeled)
    print("видалено дублікатів:", removed_duplicates)
    print("фінальна кількість:", len(kept))
    print("збережено в", output)


if __name__ == "__main__":
    main()
