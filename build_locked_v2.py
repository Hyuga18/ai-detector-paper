"""Build `data/locked_v2.jsonl`: a fresh, once-only human test set (>= 150 words) disjoint from every split.

Strata and sources (licenses from each dataset card; revisions pinned in `V2_REVISIONS`):
  - academic_stem: PubMedQA pqa_unlabeled (MIT) + arXiv 2017-2021 abstracts (CC0) not in `calibration_pool`,
    from the cached v1 candidates plus a fresh fetch with a new seed; 330 PubMed + 330 arXiv (33 per year x CS/non-CS).
  - student_l2: unused ELLIPSE essays (CC-BY-4.0). Only prompts absent from `cal` (so disjoint from
    `cal_fit` / `select`); these are the 11 prompts of the retired v1 `locked_ood_test`.
  - general: new pre-Nov-2022 sources for RAID's 5 domains (a real shift away from RAID's own human text):
    books = PG-19 public-domain passages, wiki = Wikipedia 2022-03-01 leads, news = CNN articles (CNN/DailyMail),
    reddit = OpenAI TL;DR posts (from webis-tldr-17), reviews = Amazon polarity reviews.
Every doc passes Step 0 hygiene, the `>= 150`-word gate, id exclusion, and MinHash near-duplicate removal
against `calibration_pool`, `raid_expanded`, legacy RAID samples, RAID raw candidates, and pre-2022 human texts.
"""
import json
from pathlib import Path
import random
import re

import pandas as pd

import build_calibration_pool as bcp
from eval_zeroshot_scaling import _write_text_atomic

ROOT = Path(__file__).resolve().parent
V2_SOURCES = ROOT / "data" / "v2_sources"
OUT = ROOT / "data" / "locked_v2.jsonl"
MANIFEST = ROOT / "results" / "locked_v2_manifest.json"
SEED = 2026
MIN_WORDS = 150
MAX_WORDS = 450
PASSAGE_TARGET = 220
PER_GENERAL_DOMAIN = 130  # 650 per stratum: n >= 628 lets 2 FPs pass CP95 <= 1%

V2_REVISIONS = {
    **bcp.DATASET_REVISIONS,
    "emozilla/pg19": "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
    "legacy-datasets/wikipedia": "97a0b052c326b45fb68593a14972d9eed884cd17",
    "abisee/cnn_dailymail": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
    "UCL-DARK/openai-tldr-filtered": "e1f66b8955c7ba9faf70d24a2e104ea08853b25e",
    "fancyzhx/amazon_polarity": "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289",
}
LICENSES = {
    "qiaojin/PubMedQA": "MIT",
    "gfissore/arxiv-abstracts-2021": "CC0-1.0",
    "scrosseye/ELLIPSE-Corpus": "CC-BY-4.0",
    "emozilla/pg19": "Apache-2.0 (card); texts are pre-1919 public-domain books",
    "legacy-datasets/wikipedia": "CC-BY-SA-3.0 / GFDL",
    "abisee/cnn_dailymail": "Apache-2.0 (card; underlying articles are CNN's)",
    "UCL-DARK/openai-tldr-filtered": "CC-BY-4.0",
    "fancyzhx/amazon_polarity": "Apache-2.0 (card; underlying reviews are Amazon users')",
}

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
CNN_DATELINE_RE = re.compile(r"^.{0,80}?\(CNN\)\s*(?:--|-)?\s*")


def _unwrap(par: str) -> str:
    return re.sub(r"\s+", " ", par).strip()


def _is_heading(par: str) -> bool:
    return len(par.split()) < 8 and not par.rstrip().endswith((".", "!", "?", '"'))


def truncate_at_sentence(text: str, max_words: int = MAX_WORDS) -> str:
    out: list[str] = []
    n = 0
    for sent in SENT_SPLIT_RE.split(text.strip()):
        k = len(sent.split())
        if n + k > max_words:
            break
        out.append(sent)
        n += k
    return " ".join(out)


def extract_pg19_passage(text: str) -> str | None:
    """Whole paragraphs from the middle of a book until ~PASSAGE_TARGET words, never across a heading."""
    paras = [_unwrap(p) for p in re.split(r"\n\s*\n", text) if p.strip()]
    got: list[str] = []
    for par in paras[len(paras) // 2 :]:
        if _is_heading(par):
            if sum(len(p.split()) for p in got) >= MIN_WORDS:
                break
            got = []
            continue
        got.append(par)
        if sum(len(p.split()) for p in got) >= PASSAGE_TARGET:
            break
    n = sum(len(p.split()) for p in got)
    if n < MIN_WORDS:
        return None
    return "\n\n".join(got) if n <= MAX_WORDS else truncate_at_sentence(" ".join(got))


def extract_wiki_lead(text: str) -> str | None:
    """The lead section: paragraphs before the first section heading."""
    lead: list[str] = []
    for par in (p.strip() for p in text.split("\n")):
        if not par:
            continue
        if _is_heading(par):
            break
        lead.append(par)
    joined = "\n\n".join(lead)
    if len(joined.split()) < MIN_WORDS:
        return None
    return joined if len(joined.split()) <= MAX_WORDS else truncate_at_sentence(" ".join(lead))


def clean_news_article(article: str) -> str:
    return truncate_at_sentence(CNN_DATELINE_RE.sub("", _unwrap(article), count=1))


def filter_candidates(rows: list[dict], *, ref_ids: set[str], ref_texts: list[str]) -> tuple[list[dict], dict]:
    """Drop known ids, docs under MIN_WORDS, and near-duplicates of the reference or of earlier rows."""
    fresh = [r for r in rows if r["id"] not in ref_ids]
    long_enough = [r for r in fresh if r["word_count"] >= MIN_WORDS]
    kept, d_ref, d_int = bcp.deduplicate_against_reference(long_enough, ref_texts)
    return kept, {
        "in": len(rows),
        "known_id": len(rows) - len(fresh),
        "under_min_words": len(fresh) - len(long_enough),
        "near_dup_reference": d_ref,
        "near_dup_internal": d_int,
        "kept": len(kept),
    }


def balanced_take(rows: list[dict], *, key, cap: int, seed: int = SEED) -> list[dict]:
    """Seeded shuffle, then at most `cap` rows per key value."""
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    counts: dict = {}
    out = []
    for r in shuffled:
        k = key(r)
        if counts.get(k, 0) < cap:
            counts[k] = counts.get(k, 0) + 1
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Fetching (network; cached under data/v2_sources/)
# ---------------------------------------------------------------------------


def _row(doc_id: str, stratum: str, source: str, domain: str, raw: str, *, group_id: str | None = None, **extra) -> dict | None:
    if not bcp.is_clean_prose(raw, min_words=MIN_WORDS):
        return None
    cleaned, meta = bcp.apply_step0_hygiene(raw)
    return {
        "id": doc_id, "stratum": stratum, "source": source, "license": LICENSES[source],
        "revision": V2_REVISIONS[source], "domain": domain, "group_id": group_id or doc_id,
        "clean_text": cleaned, **meta, **extra,
    }


def _cached(name: str, fetch) -> list[dict]:
    path = V2_SOURCES / name
    if path.exists():
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in fetch() if r is not None]
    _write_text_atomic("".join(json.dumps(r) + "\n" for r in rows), path)
    print(f"[locked_v2] cached {len(rows)} rows -> {path}")
    return rows


def _rows_pages(dataset: str, config: str, split: str, n_total: int, n_pages: int, seed: int):
    rng = random.Random(seed)
    offsets = rng.sample(range(0, n_total - 100, 100), n_pages)
    for off in offsets:
        page = bcp._fetch_rows_polite(dataset, config, split, off, 100, revision=V2_REVISIONS[dataset])["rows"]
        for item in page:
            yield int(item["row_idx"]), item["row"]


def fetch_books() -> list[dict]:
    from huggingface_hub import hf_hub_download

    out = []
    for split, fname in (
        ("test", "data/test-00000-of-00001-29a571947c0b5ccc.parquet"),
        ("validation", "data/validation-00000-of-00001-0f92e2337f79aeac.parquet"),
    ):
        path = hf_hub_download(
            "emozilla/pg19", fname, repo_type="dataset", revision=V2_REVISIONS["emozilla/pg19"], cache_dir=V2_SOURCES / "hf"
        )
        for rec in pd.read_parquet(path).itertuples(index=False):
            passage = extract_pg19_passage(str(rec.text))
            if passage is None:
                continue
            book = str(rec.url).rstrip("/").split("/")[-1] or str(rec.short_book_title)
            out.append(_row(f"pg19:{split}:{book}", "general", "emozilla/pg19", "books", passage,
                            primary_category=f"pub_{rec.publication_date}"))
    return out


def fetch_wiki(n_row_groups: int = 2) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    rng = random.Random(SEED)
    fs = HfFileSystem()
    out = []
    for file_idx in rng.sample(range(41), n_row_groups):
        path = (
            f"datasets/legacy-datasets/wikipedia@{V2_REVISIONS['legacy-datasets/wikipedia']}"
            f"/data/20220301.en/train-{file_idx:05d}-of-00041.parquet"
        )
        with fs.open(path, block_size=2**20) as fh:
            pf = pq.ParquetFile(fh)
            tb = pf.read_row_group(rng.randrange(pf.metadata.num_row_groups), columns=["id", "title", "text"])
        for rec in tb.to_pylist():
            lead = extract_wiki_lead(rec["text"])
            if lead:
                out.append(_row(f"wiki20220301:{rec['id']}", "general", "legacy-datasets/wikipedia", "wiki", lead,
                                primary_category=rec["title"]))
    return out


def fetch_news(n_pages: int = 40) -> list[dict]:
    out = []
    for _, row in _rows_pages("abisee/cnn_dailymail", "3.0.0", "test", 11_490, n_pages, SEED):
        art = str(row["article"])
        if "(CNN)" not in art[:100]:
            continue  # CNN only; Daily Mail pages carry bylines and photo boilerplate
        out.append(_row(f"cnn:{row['id']}", "general", "abisee/cnn_dailymail", "news", clean_news_article(art)))
    return out


def fetch_reddit(n_pages: int = 8) -> list[dict]:
    return [
        _row(f"tldr:{row['id']}", "general", "UCL-DARK/openai-tldr-filtered", "reddit", str(row["post"]),
             primary_category=str(row.get("subreddit")))
        for _, row in _rows_pages("UCL-DARK/openai-tldr-filtered", "default", "test", 6_553, n_pages, SEED)
    ]


def fetch_reviews(n_pages: int = 60) -> list[dict]:
    return [
        _row(f"amazon_polarity:train:{idx}", "general", "fancyzhx/amazon_polarity", "reviews", str(row["content"]))
        for idx, row in _rows_pages("fancyzhx/amazon_polarity", "amazon_polarity", "train", 3_600_000, n_pages, SEED)
    ]


def _reference() -> tuple[set[str], list[str]]:
    ids: set[str] = set()
    texts: list[str] = []
    for path, key in (
        (bcp.CAL_POOL_OUT, "clean_text"),
        (bcp.RAID_EXPANDED_OUT, "clean_text"),
        (ROOT / "data" / "raid_sample.jsonl", "generation"),
        (bcp.SOURCES_DIR / "raid_raw_candidates.jsonl", "generation"),
        (ROOT / "data" / "pre2022_human.jsonl", "text"),
    ):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ids.add(str(r["id"]))
                texts.append(str(r.get(key) or ""))
    return ids, texts


def build() -> dict:
    ref_ids, ref_texts = _reference()
    pool = pd.read_json(bcp.CAL_POOL_OUT, lines=True)
    stats: dict[str, dict] = {}
    final: list[dict] = []

    # academic_stem: unused v1 candidates + a fresh fetch with a new seed (same pinned revisions).
    aca = [
        *bcp.fetch_pubmed_candidates(),
        *bcp.fetch_pubmed_candidates(700, seed=SEED, cache_dir=V2_SOURCES),
        *bcp.fetch_arxiv_candidates(),
        *bcp.fetch_arxiv_candidates(90, seed=SEED, cache_dir=V2_SOURCES),
    ]
    aca = list({r["id"]: {**r, "revision": V2_REVISIONS[r["source"].split(":")[0]]} for r in aca}.values())
    kept, stats["academic_stem"] = filter_candidates(aca, ref_ids=ref_ids, ref_texts=ref_texts)
    pub = balanced_take([r for r in kept if r["domain"] == "pubmed_biomed"], key=lambda r: 0, cap=330)
    arx = balanced_take(
        [r for r in kept if r["domain"] != "pubmed_biomed"], key=lambda r: (r["year"], r["domain"]), cap=33
    )
    final += pub + arx
    ref_texts += [r["clean_text"] for r in pub + arx]

    # student_l2: unused ELLIPSE essays on prompts never used in `cal`.
    cal_prompts = set(pool.loc[(pool["stratum"] == "student_l2") & (pool["split"] == "cal"), "prompt"])
    ell, _ = bcp.fetch_ellipse_candidates()
    ell = [{**r, "revision": V2_REVISIONS["scrosseye/ELLIPSE-Corpus"]} for r in ell if r["prompt"] not in cal_prompts]
    kept, stats["student_l2"] = filter_candidates(ell, ref_ids=ref_ids, ref_texts=ref_texts)
    final += kept
    ref_texts += [r["clean_text"] for r in kept]

    # general: new sources, PER_GENERAL_DOMAIN per RAID domain.
    gen = [
        *_cached("pg19_passages.jsonl", fetch_books),
        *_cached("wikipedia_20220301_leads.jsonl", fetch_wiki),
        *_cached("cnn_articles.jsonl", fetch_news),
        *_cached("tldr_posts.jsonl", fetch_reddit),
        *_cached("amazon_polarity_reviews.jsonl", fetch_reviews),
    ]
    gen = balanced_take(gen, key=lambda r: r["domain"], cap=10 * PER_GENERAL_DOMAIN)  # shuffle before dedup
    kept, stats["general"] = filter_candidates(gen, ref_ids=ref_ids, ref_texts=ref_texts)
    final += balanced_take(kept, key=lambda r: r["domain"], cap=PER_GENERAL_DOMAIN)

    final = [{**r, "split": "locked_v2"} for r in final]
    ids = [r["id"] for r in final]
    if len(ids) != len(set(ids)) or set(ids) & ref_ids or any(r["word_count"] < MIN_WORDS for r in final):
        raise RuntimeError("locked_v2 invariant violated (duplicate id, known id, or < 150 words)")
    _write_text_atomic("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final), OUT)

    df = pd.DataFrame(final)
    manifest = {
        "output": "data/locked_v2.jsonl",
        "purpose": "held-out human FPR test, scored once for the pre-registered config (docs/preregistration_v2.md)",
        "min_words": MIN_WORDS,
        "seed": SEED,
        "sources": {
            s: {"revision": V2_REVISIONS[s], "license": LICENSES[s], "n": int((df["source"].str.split(":").str[0] == s).sum())}
            for s in sorted({r["source"].split(":")[0] for r in final})
        },
        "n_by_stratum": {k: int(v) for k, v in df["stratum"].value_counts().sort_index().items()},
        "n_by_stratum_domain": {f"{a}:{b}": int(v) for (a, b), v in df.groupby(["stratum", "domain"]).size().items()},
        "n_by_length_bin": {k: int(v) for k, v in df["length_bin"].value_counts().sort_index().items()},
        "hygiene_notices": int(df["hygiene_notice"].sum()),
        "filter_stats": stats,
        "student_l2_prompts": sorted(df.loc[df["stratum"] == "student_l2", "prompt"].unique().tolist()),
        "notes": [
            "student_l2 draws only on the 11 ELLIPSE prompts of the retired v1 locked_ood_test (no prompt overlap with cal_fit/select); 9 of them still had unused >= 150-word essays.",
            "general comes from sources outside RAID: a deliberate distribution shift from RAID human text.",
            "Dedup reference: calibration_pool, raid_expanded, raid_sample, RAID raw candidates, pre2022_human.",
        ],
    }
    _write_text_atomic(json.dumps(manifest, indent=2) + "\n", MANIFEST)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
