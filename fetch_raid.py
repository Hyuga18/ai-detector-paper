"""Pull a small, balanced RAID sample through the Hugging Face datasets-server filter API.

Writes data/raid_sample.jsonl. Re-running with the same SEED gives the same sample.
"""
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SEED = 13
API = "https://datasets-server.huggingface.co/filter"
RAID_REVISION = "865cac74188466cb0c3b7574a10204007b57a459"
DOMAINS = ["abstracts", "books", "news"]
# Chat models: closest to what students actually use.
CHAT_MODELS = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat"]
OUT = Path(__file__).parent / "data" / "raid_sample.jsonl"
KEEP = ["id", "source_id", "model", "decoding", "attack", "domain", "generation"]


def fetch(where: str, n: int, rng: random.Random) -> list[dict]:
    """n rows matching `where`, taken from random offsets (filter results come back in file order)."""

    def call(offset: int, length: int) -> dict:
        q = urllib.parse.urlencode({"dataset": "liamdugan/raid", "config": "raid", "split": "train",
                                    "revision": RAID_REVISION,
                                    "where": where, "offset": offset, "length": length})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{API}?{q}", timeout=120) as r:
                    x_rev = r.headers.get("X-Revision")
                    if x_rev and x_rev != RAID_REVISION:
                        raise RuntimeError(f"RAID revision mismatch: got {x_rev!r}, expected {RAID_REVISION!r}")
                    return json.load(r)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
                time.sleep(2 ** attempt)
        raise RuntimeError(f"datasets-server failed for {where} @ {offset}")

    total = call(0, 1)["num_rows_total"]
    # ponytail: pages of 10 at random offsets, not a true uniform sample; fine at this size.
    rows, seen = [], set()
    while len(rows) < min(n, total):
        page = call(rng.randrange(max(total - 10, 1)), 10)["rows"]
        for r in page:
            row = r["row"]
            if row["id"] not in seen and len(rows) < n:
                seen.add(row["id"])
                rows.append({k: row[k] for k in KEEP})
    return rows


def main() -> None:
    rng = random.Random(SEED)
    rows = []
    for d in DOMAINS:
        for attack in ["none", "paraphrase"]:
            rows += fetch(f"\"model\"='human' AND \"attack\"='{attack}' AND \"domain\"='{d}'", 300 if attack == "none" else 100, rng)
            for m in CHAT_MODELS:
                rows += fetch(f"\"model\"='{m}' AND \"attack\"='{attack}' AND \"domain\"='{d}'", 50 if attack == "none" else 17, rng)
        print(d, len(rows))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r) for r in rows))
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
