"""Archive a deterministic sample of the public ARC-Challenge validation split."""
import hashlib
import json
from pathlib import Path
import random
from urllib.parse import urlencode
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "arc"
BASE = "https://datasets-server.huggingface.co/rows?"
CONFIG = {"dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "validation"}


def main():
    OUT.mkdir(exist_ok=True)
    source_pages = []
    candidates = []
    for offset in range(0, 300, 100):
        path = OUT / f"rows-{offset}.json"
        url = BASE + urlencode({**CONFIG, "offset": offset, "length": 100})
        if not path.exists():
            with urlopen(url, timeout=30) as response:
                data = response.read()
            page = json.loads(data)
            if not page["rows"]:
                raise ValueError(f"No rows at offset {offset}")
            path.write_bytes(data)
        data = path.read_bytes()
        source_pages.append(dict(url=url, file=path.name, sha256=hashlib.sha256(data).hexdigest()))
        candidates.extend(entry["row"] for entry in json.loads(data)["rows"])
    unique = {}
    for row in candidates:
        labels = row["choices"]["label"]
        choices = row["choices"]["text"]
        if len(labels) == len(set(labels)) == len(set(choices)) == 4 and row["answerKey"] in labels:
            unique[row["id"]] = dict(kind="ARC-Challenge validation", source_id=row["id"],
                                    question=row["question"], choices=choices, answer="ABCD"[labels.index(row["answerKey"])])
    chosen = random.Random(728044).sample(sorted(unique), 40)
    (OUT / "sample.json").write_text(json.dumps([unique[key] for key in chosen], indent=2) + "\n", encoding="utf-8")
    (OUT / "sources.json").write_text(json.dumps(source_pages, indent=2) + "\n", encoding="utf-8")
    print(f"Archived 40 of {len(unique)} eligible ARC-Challenge validation questions")


if __name__ == "__main__":
    main()
