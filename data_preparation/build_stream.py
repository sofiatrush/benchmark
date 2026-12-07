"""Формує data/stream_posts.csv: потік постів за вересень 2026 для запуску каскаду.

Фільтри мови, довжини й футерів ті самі, що й для пар (load_posts), але футери шукаються на самих постах потоку.
Дублікати не прибираються: саме їх каскад і має знайти.

Запуск з кореня репозиторію: python3 data_preparation/build_stream.py
"""
import csv
import json
from pathlib import Path

from data import download, load_posts

STREAM_MONTHS = ["09_2026"]
STREAM_PATH = "data/stream_posts.csv"


def read_stream_records() -> list[dict]:
    records = []
    for month in STREAM_MONTHS:
        with open(download(f"data/{month}.jsonl"), encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                records.append({
                    "channel": record.get("channel") or "",
                    "date": record["date"],
                    "raw": record.get("post_text_redacted") or "",
                })
    return records


def main() -> None:
    records = read_stream_records()
    posts = load_posts(records)

    output = Path(STREAM_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["post_id", "channel", "date", "text"])
        for post in posts:
            writer.writerow([post["id"], post["channel"], post["date"], post["text"]])

    print("постів за місяці", ", ".join(STREAM_MONTHS), ":", len(records))
    print("після фільтра мови та довжини:", len(posts))
    print("збережено в", output)


if __name__ == "__main__":
    main()
