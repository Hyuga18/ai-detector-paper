"""AD-14: Expanded RAID sample + >= 1,000/stratum clean human calibration pool.

Builds two disjoint, hygiene-cleaned, MinHash-deduplicated datasets without touching legacy
data/raid_sample.jsonl or data/pre2022_human.jsonl:
  1. data/calibration_pool.jsonl (4,200 clean human docs: 1,000 cal + 400 locked_ood_test per stratum)
     - academic_stem: 700 pre-2019 PubMedQA (pqa_unlabeled, MIT) + 700 2017-2021 arXiv (CC0,
       140/year balanced across cs.* and non-CS, replacing AD-30's 6-month clustered sample)
     - student_l2: 1,400 pre-Nov-2022 ELLIPSE US ELL grades 8-12 essays (CC BY 4.0), split
       strictly by prompt (0 shared prompts between cal and locked_ood_test)
     - general: 1,400 unique-source RAID clean human docs across 5 English prose domains
       (books, news, reddit, reviews, wiki; 280/domain = 200 cal + 80 locked_ood_test)
  2. data/raid_expanded.jsonl (6 English prose domains: abstracts, books, news, reddit, reviews,
     wiki; 6 chat models + human; clean + 10 non-paraphrase attacks + held-out paraphrase_test),
     with all general calibration source_ids excluded and strict GroupShuffleSplit(groups=source_id)
     across train (60%), val_cal (20%), and test (20%).

Outputs:
  - data/calibration_pool.jsonl
  - data/raid_expanded.jsonl
  - results/calibration_pool_manifest.json (committed summary, counts, licenses, CP95 bounds, hashes)
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request
import zlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from baseline_ppl import ROOT, SEED
from eval_pre2022_human import (
    DATASET_REVISIONS,
    RAID_PATH as LEGACY_RAID_PATH,
    _fetch_rows,
    _primary_arxiv_category,
    clean_text,
    is_clean_prose,
    is_pre2022_arxiv_id,
    text_prefix,
)
from eval_zeroshot_scaling import (
    _write_text_atomic,
    clopper_pearson_upper,
    compute_corpus_sha256,
)
import hygiene

RAID_DOMAINS = ("abstracts", "books", "news", "reddit", "reviews", "wiki")
GENERAL_DOMAINS = ("books", "news", "reddit", "reviews", "wiki")
ALL_RAID_DOMAIN_ORDER = ("abstracts", "books", "news", "poetry", "recipes", "reddit", "reviews", "wiki")
CHAT_MODELS = ("chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat")
NON_PARAPHRASE_ATTACKS = (
    "alternative_spelling",
    "article_deletion",
    "homoglyph",
    "insert_paragraphs",
    "number",
    "perplexity_misspelling",
    "synonym",
    "upper_lower",
    "whitespace",
    "zero_width_space",
)
ARXIV_YEARS = (2017, 2018, 2019, 2020, 2021)
# Verified offset windows in gfissore/arxiv-abstracts-2021 (1,999,486 rows total).
ARXIV_YEAR_OFFSETS: dict[int, tuple[int, int]] = {
    2017: (803_000, 932_000),
    2018: (928_000, 1_072_000),
    2019: (1_066_000, 1_232_000),
    2020: (1_226_000, 1_412_000),
    2021: (1_406_000, 1_590_000),
}
PUBMED_UNLABELED_ROWS = 61_249

RAID_TRAIN_CSV_URL = (
    f"https://huggingface.co/datasets/liamdugan/raid/resolve/{DATASET_REVISIONS['liamdugan/raid']}/train.csv"
)
RAID_TRAIN_CSV_BYTES = 11_779_491_051
RAID_TRAIN_CSV_LFS_SHA256 = "52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4"
RAID_TRAIN_NONE_URL = "https://dataset.raid-bench.xyz/train_none.csv"
RAID_TRAIN_NONE_BYTES = 801_662_741
RAID_TRAIN_NONE_ETAG = '"a3b0661bddab1f7e63499e8f309c5eb4-8"'
ELLIPSE_TRAIN_URL = (
    "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/"
    f"{DATASET_REVISIONS['scrosseye/ELLIPSE-Corpus']}/ELLIPSE_Final_github_train.csv"
)

SOURCES_DIR = ROOT / "data" / "v1_sources"
CAL_POOL_OUT = ROOT / "data" / "calibration_pool.jsonl"
RAID_EXPANDED_OUT = ROOT / "data" / "raid_expanded.jsonl"
MANIFEST_OUT = ROOT / "results" / "calibration_pool_manifest.json"

MIN_WORDS_HUMAN = 80
MIN_WORDS_RAID = 50
CAL_PER_STRATUM = 1000
OOD_PER_STRATUM = 400
DEFAULT_JACCARD_THRESHOLD = 0.50
MINHASH_PRIME = (1 << 31) - 1  # 2,147,483,647; (P-1)^2 + (P-1) < 2^63, overflow-free in uint64.
USER_AGENT = "ai-detector-paper/0.6"

# Lowercase alphanumeric tokens for exact hashing and shingling (keeps terms like gpt4, 2021).
SHINGLE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

# Anonymization markers used in ELLIPSE / Feedback Prize / ASAP student essays.
ELLIPSE_ANON_RE = re.compile(
    r"(?:@[A-Z]{2,}\d*|\b(?:Generic_[A-Za-z]+|"
    r"(?:STUDENT|TEACHER|SCHOOL|LOCATION|PROPER|GENERIC|CITY|STATE|COUNTRY)_NAME\d*)\b)"
)
UUID_LINE_RE = re.compile(
    r"(?:^|\n)([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12},)"
)
RAID_CSV_COLS = (
    "id",
    "adv_source_id",
    "source_id",
    "model",
    "decoding",
    "repetition_penalty",
    "attack",
    "domain",
    "title",
    "prompt",
    "generation",
)
# Allow multi-paragraph RAID book summaries exceeding Python's default 128 KB CSV field limit.
if csv.field_size_limit() < 4 * 1024 * 1024:
    csv.field_size_limit(4 * 1024 * 1024)
ELLIPSE_TRAIT_COLS = (
    "Overall",
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions",
)

DATASET_LICENSES: dict[str, dict[str, str]] = {
    "liamdugan/raid": {
        "license": "MIT",
        "revision": DATASET_REVISIONS["liamdugan/raid"],
        "train_csv_lfs_sha256": RAID_TRAIN_CSV_LFS_SHA256,
        "train_none_etag": RAID_TRAIN_NONE_ETAG,
        "provenance": "ACL 2024 human sources across 6 English prose domains + 6 chat models + 11 attacks",
        "url": "https://huggingface.co/datasets/liamdugan/raid",
        "citation": "Dugan et al. (ACL 2024), RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors",
        "app_status": "Permissive (research + public app)",
    },
    "qiaojin/PubMedQA:pqa_unlabeled": {
        "license": "MIT",
        "revision": DATASET_REVISIONS["qiaojin/PubMedQA"],
        "provenance": "Strictly pre-2019 peer-reviewed PubMed biomedical abstracts (EMNLP 2019)",
        "url": "https://huggingface.co/datasets/qiaojin/PubMedQA",
        "citation": "Jin et al. (EMNLP-IJCNLP 2019), PubMedQA: A Dataset for Biomedical Research Question Answering",
        "app_status": "Permissive (research + public app)",
    },
    "gfissore/arxiv-abstracts-2021": {
        "license": "CC0-1.0",
        "revision": DATASET_REVISIONS["gfissore/arxiv-abstracts-2021"],
        "provenance": "Strictly pre-2022 arXiv abstracts stratified evenly across 2017-2021 (YYMM IDs)",
        "url": "https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021",
        "citation": "arXiv.org bulk metadata snapshot through Dec 2021 (Cornell University)",
        "app_status": "Permissive (research + public app)",
    },
    "scrosseye/ELLIPSE-Corpus": {
        "license": "CC-BY-4.0",
        "revision": DATASET_REVISIONS["scrosseye/ELLIPSE-Corpus"],
        "provenance": "Pre-Nov-2022 US grades 8-12 ELL standardized-test essays (Kaggle Feedback Prize Aug-Nov 2022)",
        "url": "https://github.com/scrosseye/ELLIPSE-Corpus",
        "citation": "Crossley et al. (2023), International Journal of Learner Corpus Research 9(2): 248-269",
        "app_status": "Permissive with attribution (research + public app)",
    },
    "ELI-Data-Mining-Group/PELIC-dataset": {
        "license": "CC-BY-NC-ND-4.0",
        "provenance": "Pre-2020 University of Pittsburgh ESL learner corpus (Zenodo 2020)",
        "url": "https://github.com/ELI-Data-Mining-Group/PELIC-dataset",
        "citation": "Juffs, Han, & Naismith (2020), Zenodo doi:10.5281/zenodo.3991977",
        "app_status": "Excluded from AD-14; deferred strictly to non-commercial eval in AD-20",
    },
    "ICNALE/WE": {
        "license": "CC-BY-NC-ND-3.0",
        "provenance": "Asian university L2 English written essays (requires academic registration)",
        "url": "http://language.sakura.ne.jp/icnale.html",
        "citation": "Ishikawa (2013/2023), The ICNALE Guide",
        "app_status": "Excluded from AD-14; deferred pending manual registration in AD-20",
    },
}


# ---------------------------------------------------------------------------
# Pure normalization, MinHash LSH, parsing, and split helpers
# ---------------------------------------------------------------------------


def length_bin(word_count: int) -> str:
    """Bucket word count into AD-16/AD-39 conformal length-gating bins."""
    if word_count < 0:
        raise ValueError(f"word_count must be >= 0, got {word_count}")
    if word_count < 150:
        return "under_150"
    if word_count < 300:
        return "150_299"
    return "300_plus"


def normalized_text_sha256(text: str) -> str:
    """Exact duplicate fingerprint over lowercased, single-spaced alphanumeric tokens."""
    norm = " ".join(SHINGLE_TOKEN_RE.findall(clean_text(text).lower()))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def parse_arxiv_year_month(arxiv_id: str) -> tuple[int, int] | None:
    """Return (year, month) for modern pre-November-2022 arXiv IDs, else None."""
    s = str(arxiv_id).strip()
    if not is_pre2022_arxiv_id(s):
        return None
    return 2000 + int(s[:2]), int(s[2:4])


def word_shingles(text: str, k: int = 5) -> set[int]:
    """Deterministic 31-bit CRC32 hashes of lowercase alphanumeric k-shingles."""
    if k < 1:
        raise ValueError(f"shingle k must be >= 1, got {k}")
    words = SHINGLE_TOKEN_RE.findall(text.lower())
    if not words:
        return set()
    if len(words) <= k:
        joined = " ".join(words).encode("utf-8")
        return {zlib.crc32(joined) % MINHASH_PRIME}
    return {
        zlib.crc32(" ".join(words[i : i + k]).encode("utf-8")) % MINHASH_PRIME
        for i in range(len(words) - k + 1)
    }


def _minhash_params(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MINHASH_PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, MINHASH_PRIME, size=num_perm, dtype=np.uint64)
    return a, b


def minhash_signature(shingles: set[int], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute vectorized uint32 MinHash signature of length len(a)."""
    if not shingles:
        return np.full(len(a), MINHASH_PRIME, dtype=np.uint32)
    vals = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))[:, None]
    hashes = (vals * a[None, :] + b[None, :]) % np.uint64(MINHASH_PRIME)
    return hashes.min(axis=0).astype(np.uint32)


def exact_jaccard(s1: set[int], s2: set[int]) -> float:
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    return inter / (len(s1) + len(s2) - inter)


def _validate_minhash_args(threshold: float, shingle_k: int, num_perm: int, num_bands: int) -> int:
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    if shingle_k < 1:
        raise ValueError(f"shingle_k must be >= 1, got {shingle_k}")
    if num_perm < 1 or num_bands < 1 or num_perm % num_bands != 0:
        raise ValueError(f"num_perm ({num_perm}) must be a positive multiple of num_bands ({num_bands})")
    return num_perm // num_bands


def find_near_duplicates(
    ids: list[str],
    texts: list[str],
    *,
    threshold: float = DEFAULT_JACCARD_THRESHOLD,
    shingle_k: int = 5,
    num_perm: int = 128,
    num_bands: int = 32,
    seed: int = SEED,
) -> list[tuple[str, str, float]]:
    """Return all (id_a, id_b, exact_jaccard) pairs with exact or LSH-verified Jaccard >= threshold."""
    if len(ids) != len(texts):
        raise ValueError(f"ids length ({len(ids)}) != texts length ({len(texts)})")
    if len(ids) != len(set(ids)):
        raise ValueError("ids must be unique")
    rows_per_band = _validate_minhash_args(threshold, shingle_k, num_perm, num_bands)
    if len(ids) < 2:
        return []

    a, b = _minhash_params(num_perm, seed)
    fps = [normalized_text_sha256(t) for t in texts]
    shingle_sets = [word_shingles(t, k=shingle_k) for t in texts]
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    exact_buckets: dict[str, list[int]] = defaultdict(list)
    candidates: set[tuple[int, int]] = set()

    for idx, (fp, sh) in enumerate(zip(fps, shingle_sets)):
        for prev in exact_buckets[fp]:
            candidates.add((prev, idx))
        exact_buckets[fp].append(idx)
        if not sh:
            continue
        sig = minhash_signature(sh, a, b)
        for band in range(num_bands):
            s = band * rows_per_band
            key = (band, sig[s : s + rows_per_band].tobytes())
            for prev in buckets[key]:
                candidates.add((prev, idx))
            buckets[key].append(idx)

    matches: list[tuple[str, str, float]] = []
    for i, j in sorted(candidates):
        if fps[i] == fps[j]:
            matches.append((ids[i], ids[j], 1.0))
            continue
        jac = exact_jaccard(shingle_sets[i], shingle_sets[j])
        if jac >= threshold:
            matches.append((ids[i], ids[j], round(jac, 4)))
    return matches


def deduplicate_against_reference(
    candidates: list[dict],
    ref_texts: list[str],
    *,
    text_key: str = "clean_text",
    threshold: float = DEFAULT_JACCARD_THRESHOLD,
    shingle_k: int = 5,
    num_perm: int = 128,
    num_bands: int = 32,
    seed: int = SEED,
) -> tuple[list[dict], int, int]:
    """Drop candidates duplicating any ref_text or earlier kept candidate (exact, prefix, or MinHash)."""
    rows_per_band = _validate_minhash_args(threshold, shingle_k, num_perm, num_bands)
    a, b = _minhash_params(num_perm, seed)

    ref_hashes: set[str] = set()
    ref_prefixes: set[str] = set()
    ref_shingles: list[set[int]] = []
    ref_buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    for r_idx, rt in enumerate(ref_texts):
        ref_hashes.add(normalized_text_sha256(rt))
        pref = text_prefix(rt)
        if pref:
            ref_prefixes.add(pref)
        sh = word_shingles(rt, k=shingle_k)
        ref_shingles.append(sh)
        if not sh:
            continue
        sig = minhash_signature(sh, a, b)
        for band in range(num_bands):
            s = band * rows_per_band
            ref_buckets[(band, sig[s : s + rows_per_band].tobytes())].append(r_idx)

    kept: list[dict] = []
    kept_hashes: set[str] = set()
    kept_prefixes: set[str] = set()
    kept_shingles: list[set[int]] = []
    kept_buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    dropped_ref = 0
    dropped_internal = 0

    for row in candidates:
        txt = row[text_key]
        fp = normalized_text_sha256(txt)
        pref = text_prefix(txt)
        sh = word_shingles(txt, k=shingle_k)
        sig = minhash_signature(sh, a, b) if sh else None
        band_keys = (
            [(band, sig[band * rows_per_band : (band + 1) * rows_per_band].tobytes()) for band in range(num_bands)]
            if sig is not None
            else []
        )

        hit_ref = fp in ref_hashes or (bool(pref) and pref in ref_prefixes)
        if not hit_ref and band_keys:
            seen_r: set[int] = set()
            for bk in band_keys:
                for r_idx in ref_buckets.get(bk, ()):
                    if r_idx in seen_r:
                        continue
                    seen_r.add(r_idx)
                    if exact_jaccard(sh, ref_shingles[r_idx]) >= threshold:
                        hit_ref = True
                        break
                if hit_ref:
                    break
        if hit_ref:
            dropped_ref += 1
            continue

        hit_int = fp in kept_hashes or (bool(pref) and pref in kept_prefixes)
        if not hit_int and band_keys:
            seen_k: set[int] = set()
            for bk in band_keys:
                for k_idx in kept_buckets.get(bk, ()):
                    if k_idx in seen_k:
                        continue
                    seen_k.add(k_idx)
                    if exact_jaccard(sh, kept_shingles[k_idx]) >= threshold:
                        hit_int = True
                        break
                if hit_int:
                    break
        if hit_int:
            dropped_internal += 1
            continue

        k_idx = len(kept)
        kept.append(row)
        kept_hashes.add(fp)
        if pref:
            kept_prefixes.add(pref)
        kept_shingles.append(sh)
        for bk in band_keys:
            kept_buckets[bk].append(k_idx)

    return kept, dropped_ref, dropped_internal


def _normalize_prompt(val: object) -> str:
    """Normalize prompt text for case- and whitespace-insensitive grouping; empty if missing."""
    return clean_text(val).lower() if isinstance(val, str) else ""


def apply_step0_hygiene(raw_text: str) -> tuple[str, dict]:
    """Run AD-37 hygiene preserving paragraph breaks (\\n\\n) to match eval_zeroshot_scaling.py."""
    res = hygiene.clean_hygiene(raw_text)
    cleaned = res.cleaned_text.strip()
    wc = len(cleaned.split())
    return cleaned, {
        "word_count": wc,
        "length_bin": length_bin(wc),
        "hygiene_anomaly_count": int(res.total_anomalies),
        "hygiene_notice": bool(res.integrity_notice),
    }


def clean_and_filter_ellipse_text(text: str | None, *, min_words: int = MIN_WORDS_HUMAN) -> tuple[str, dict] | None:
    """Clean one ELLIPSE essay via Step 0 hygiene and reject short or placeholder-tainted texts."""
    cleaned_opt, _ = _clean_ellipse_with_reason(text, min_words=min_words)
    return cleaned_opt


def _clean_ellipse_with_reason(
    text: str | None, *, min_words: int = MIN_WORDS_HUMAN
) -> tuple[tuple[str, dict] | None, str | None]:
    """Return ((cleaned_text, meta), None) or (None, 'anon' | 'short')."""
    if not isinstance(text, str) or not text.strip():
        return None, "short"
    if ELLIPSE_ANON_RE.search(text):
        return None, "anon"
    cleaned, meta = apply_step0_hygiene(text)
    if ELLIPSE_ANON_RE.search(cleaned):
        return None, "anon"
    if meta["word_count"] < min_words:
        return None, "short"
    return (cleaned, meta), None


def parse_raid_csv_chunk(
    raw_bytes: bytes, *, at_line_start: bool = False, is_eof: bool = False
) -> list[dict]:
    """Parse complete RAID train.csv rows from an arbitrary HTTP byte-range chunk.

    Anchors at the first line-aligned UUID record and discards the trailing record unless
    is_eof is True, handling quoted multi-line generations safely.
    """
    text = raw_bytes.decode("utf-8", errors="replace")
    m = UUID_LINE_RE.search(text)
    if not m:
        return []
    start = m.start(1)
    if start == 0 and not at_line_start:
        m2 = UUID_LINE_RE.search(text, pos=37)
        if m2 is None:
            return []
        start = m2.start(1)
    try:
        rows = list(csv.reader(io.StringIO(text[start:], newline="")))
    except csv.Error:
        return []
    if not rows:
        return []
    if not is_eof:
        rows = rows[:-1]
    out: list[dict] = []
    for r in rows:
        if len(r) != len(RAID_CSV_COLS):
            continue
        rec = dict(zip(RAID_CSV_COLS, r))
        if not rec["id"] or not rec["source_id"] or rec["domain"] not in ALL_RAID_DOMAIN_ORDER:
            continue
        out.append(rec)
    return out


def split_by_prompt_budget(
    rows: list[dict], *, cal_target: int, ood_target: int, seed: int = SEED
) -> tuple[list[dict], list[dict]]:
    """Partition rows with zero shared normalized prompt into exact cal_target and ood_target subsets."""
    if cal_target < 1 or ood_target < 1:
        raise ValueError(f"targets must be >= 1, got cal={cal_target}, ood={ood_target}")
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        prompt_key = _normalize_prompt(r.get("prompt"))
        if not prompt_key:
            raise ValueError(f"row {r.get('id')} is missing a valid string prompt value")
        by_prompt[prompt_key].append(r)

    rng = random.Random(seed)
    prompts = sorted(by_prompt)
    best_pair: tuple[list[str], list[str]] | None = None
    best_gap = float("inf")
    total_avail = sum(len(v) for v in by_prompt.values())
    if total_avail < cal_target + ood_target:
        raise ValueError(f"insufficient rows ({total_avail}) for cal={cal_target} + ood={ood_target}")

    # Greedy randomized trials to find a prompt partition giving comfortable headroom to both sides.
    desired_ood_share = ood_target / (cal_target + ood_target)
    for _ in range(200):
        order = list(prompts)
        rng.shuffle(order)
        ood_p: list[str] = []
        cal_p: list[str] = []
        ood_n = cal_n = 0
        for p in order:
            cnt = len(by_prompt[p])
            if ood_n < ood_target or (
                cal_n >= cal_target and (ood_n / max(ood_n + cal_n, 1)) < desired_ood_share
            ):
                ood_p.append(p)
                ood_n += cnt
            else:
                cal_p.append(p)
                cal_n += cnt
        if cal_n >= cal_target and ood_n >= ood_target:
            gap = abs((ood_n / total_avail) - desired_ood_share)
            if gap < best_gap:
                best_gap = gap
                best_pair = (cal_p, ood_p)

    if best_pair is None:
        raise ValueError(
            f"cannot partition {len(prompts)} prompts into disjoint cal>={cal_target} and ood>={ood_target}"
        )

    cal_prompts, ood_prompts = best_pair
    cal_sel = _sample_balanced_buckets({p: list(by_prompt[p]) for p in sorted(cal_prompts)}, cal_target, rng)
    ood_sel = _sample_balanced_buckets({p: list(by_prompt[p]) for p in sorted(ood_prompts)}, ood_target, rng)
    return cal_sel, ood_sel


def _sample_balanced_buckets(
    buckets: dict[str, list[dict]], target: int, rng: random.Random
) -> list[dict]:
    """Round-robin sample `target` rows spread evenly across pre-normalized bucket keys."""
    total = sum(len(v) for v in buckets.values())
    if total < target:
        raise ValueError(f"cannot sample {target} from {total} rows")
    keys = sorted(buckets)
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[dict] = []
    idx = 0
    while len(chosen) < target:
        k = keys[idx % len(keys)]
        if buckets[k]:
            chosen.append(buckets[k].pop())
        idx += 1
    return chosen


def split_raid_by_source_id(
    rows: list[dict],
    *,
    reserved_source_ids: set[str],
    seed: int = SEED,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[list[dict], dict[str, int]]:
    """Assign strictly source_id-disjoint splits (train / val_cal / test) + held-out paraphrase_test."""
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0) or (train_frac + val_frac >= 1.0):
        raise ValueError(f"invalid split fractions: train={train_frac}, val={val_frac}")

    kept_non_para: list[dict] = []
    kept_para: list[dict] = []
    dropped_reserved = 0
    seen_ids: set[str] = set()
    dropped_dup_id = 0

    for r in rows:
        rid = r["id"]
        if rid in seen_ids:
            dropped_dup_id += 1
            continue
        seen_ids.add(rid)
        if r["source_id"] in reserved_source_ids:
            dropped_reserved += 1
            continue
        if r["attack"] == "paraphrase":
            kept_para.append(dict(r))
        else:
            kept_non_para.append(dict(r))

    if not kept_non_para:
        raise ValueError("no non-paraphrase RAID rows remaining after removing reserved source_ids")

    np_df = pd.DataFrame({"source_id": [r["source_id"] for r in kept_non_para]})
    n_groups = np_df["source_id"].nunique()
    if n_groups < 3:
        raise ValueError(f"need at least 3 distinct source_ids to split, got {n_groups}")

    holdout_frac = 1.0 - train_frac
    # GroupShuffleSplit is intentionally unstratified; keeps source_ids strictly disjoint.
    gss1 = GroupShuffleSplit(n_splits=1, test_size=holdout_frac, random_state=seed)
    tr_idx, rest_idx = next(gss1.split(np_df, groups=np_df["source_id"]))
    rest_df = np_df.iloc[rest_idx].reset_index(drop=True)
    test_share_of_rest = (holdout_frac - val_frac) / holdout_frac
    gss2 = GroupShuffleSplit(n_splits=1, test_size=test_share_of_rest, random_state=seed + 1)
    vc_rel, te_rel = next(gss2.split(rest_df, groups=rest_df["source_id"]))

    tr_set = set(tr_idx.tolist())
    vc_set = {int(rest_idx[i]) for i in vc_rel.tolist()}
    te_set = {int(rest_idx[i]) for i in te_rel.tolist()}

    train_sources: set[str] = set()
    val_sources: set[str] = set()
    test_sources: set[str] = set()
    out: list[dict] = []
    for i, r in enumerate(kept_non_para):
        row = dict(r)
        if i in tr_set:
            row["split"] = "train"
            train_sources.add(row["source_id"])
        elif i in vc_set:
            row["split"] = "val_cal"
            val_sources.add(row["source_id"])
        elif i in te_set:
            row["split"] = "test"
            test_sources.add(row["source_id"])
        else:
            raise AssertionError(f"row index {i} unassigned")
        out.append(row)

    if (train_sources & val_sources) or (train_sources & test_sources) or (val_sources & test_sources):
        raise ValueError("source_id leakage detected among train/val_cal/test splits")

    blocked_para_sources = train_sources | val_sources
    dropped_para_overlap = 0
    for r in kept_para:
        if r["source_id"] in blocked_para_sources:
            dropped_para_overlap += 1
            continue
        r["split"] = "paraphrase_test"
        out.append(r)

    return out, {
        "dropped_duplicate_id": dropped_dup_id,
        "dropped_reserved_source_overlap": dropped_reserved,
        "dropped_paraphrase_train_or_val_overlap": dropped_para_overlap,
    }


def _drop_cross_split_raid_near_dups(
    raid_rows: list[dict], *, threshold: float = DEFAULT_JACCARD_THRESHOLD, seed: int = SEED
) -> tuple[list[dict], int]:
    """Remove any lower-priority RAID row that near-duplicates a row in another split.

    Same-split rows (for example, a clean row and its synonym attack sharing one source_id) are kept.
    """
    priority = {"train": 0, "val_cal": 1, "test": 2, "paraphrase_test": 3}
    split_of = {r["id"]: r["split"] for r in raid_rows}
    pairs = find_near_duplicates(
        [r["id"] for r in raid_rows],
        [r["clean_text"] for r in raid_rows],
        threshold=threshold,
        seed=seed,
    )
    to_drop: set[str] = set()
    for id_a, id_b, _ in pairs:
        sa, sb = split_of[id_a], split_of[id_b]
        if sa == sb:
            continue
        # Test and paraphrase_test are both eval-only; same source_id between them is allowed.
        if {sa, sb} == {"test", "paraphrase_test"}:
            continue
        victim = id_b if priority[sa] <= priority[sb] else id_a
        to_drop.add(victim)
    if not to_drop:
        return raid_rows, 0
    return [r for r in raid_rows if r["id"] not in to_drop], len(to_drop)


def verify_pool_invariants(
    cal_pool: list[dict],
    raid_rows: list[dict],
    *,
    legacy_raid_texts: list[str] | None = None,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    seed: int = SEED,
) -> dict[str, int]:
    """Hard-assert zero ID, source_id, prompt, and cross-boundary MinHash near-duplicate leakage."""
    all_ids = [r["id"] for r in cal_pool] + [r["id"] for r in raid_rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate document IDs detected across calibration_pool / raid_expanded")

    valid_pool_splits = {"cal", "locked_ood_test"}
    valid_raid_splits = {"train", "val_cal", "test", "paraphrase_test"}
    for r in cal_pool:
        for req in ("id", "stratum", "split", "source", "domain", "group_id", "clean_text", "word_count", "length_bin"):
            if req not in r:
                raise ValueError(f"calibration_pool row missing field {req!r}: {r.get('id')}")
        if r["split"] not in valid_pool_splits:
            raise ValueError(f"invalid calibration_pool split {r['split']!r}: {r['id']}")

    for r in raid_rows:
        for req in ("id", "source_id", "model", "attack", "domain", "split", "clean_text"):
            if req not in r:
                raise ValueError(f"raid_expanded row missing field {req!r}: {r.get('id')}")
        if r["split"] not in valid_raid_splits:
            raise ValueError(f"invalid raid_expanded split {r['split']!r}: {r['id']}")
        if r["attack"] == "paraphrase" and r["split"] != "paraphrase_test":
            raise ValueError(f"paraphrase row leaked into split {r['split']!r}: {r['id']}")
        if r["split"] == "paraphrase_test" and r["attack"] != "paraphrase":
            raise ValueError(f"non-paraphrase row placed in paraphrase_test: {r['id']}")

    # 1. Source/group ID disjointness across all boundaries.
    cal_general_sources = {r["group_id"] for r in cal_pool if r["stratum"] == "general"}
    cal_sources_by_split: dict[str, set[str]] = defaultdict(set)
    for r in cal_pool:
        cal_sources_by_split[f"pool:{r['split']}"].add(r["group_id"])
    raid_sources_by_split: dict[str, set[str]] = defaultdict(set)
    for r in raid_rows:
        raid_sources_by_split[f"raid:{r['split']}"].add(r["source_id"])

    pool_cal_ood_overlap = len(cal_sources_by_split["pool:cal"] & cal_sources_by_split["pool:locked_ood_test"])
    if pool_cal_ood_overlap:
        raise ValueError(f"calibration_pool cal vs locked_ood_test share {pool_cal_ood_overlap} group_id(s)")

    all_raid_sources = set().union(*raid_sources_by_split.values()) if raid_sources_by_split else set()
    gen_vs_raid = len(cal_general_sources & all_raid_sources)
    if gen_vs_raid:
        raise ValueError(f"general calibration shares {gen_vs_raid} source_id(s) with raid_expanded")

    raid_pairs = [
        ("raid:train", "raid:val_cal"),
        ("raid:train", "raid:test"),
        ("raid:val_cal", "raid:test"),
        ("raid:train", "raid:paraphrase_test"),
        ("raid:val_cal", "raid:paraphrase_test"),
    ]
    for a_k, b_k in raid_pairs:
        ov = len(raid_sources_by_split[a_k] & raid_sources_by_split[b_k])
        if ov:
            raise ValueError(f"RAID source_id leakage between {a_k} and {b_k}: {ov} shared")

    # 2. ELLIPSE normalized prompt disjointness between cal and locked_ood_test.
    stu_cal_p: set[str] = set()
    stu_ood_p: set[str] = set()
    for r in cal_pool:
        if r["stratum"] != "student_l2":
            continue
        pk = _normalize_prompt(r.get("prompt"))
        if not pk:
            raise ValueError(f"student_l2 row missing valid prompt: {r['id']}")
        if r["split"] == "cal":
            stu_cal_p.add(pk)
        else:
            stu_ood_p.add(pk)
    shared_prompts = sorted(stu_cal_p & stu_ood_p)
    if shared_prompts:
        raise ValueError(f"ELLIPSE prompt leakage between cal and locked_ood_test: {shared_prompts}")

    # 3. Single-pass internal calibration_pool uniqueness + cross-boundary near-duplicate check.
    bucket_of: dict[str, str] = {}
    comb_ids: list[str] = []
    comb_texts: list[str] = []
    for r in cal_pool:
        rid = r["id"]
        comb_ids.append(rid)
        comb_texts.append(r["clean_text"])
        bucket_of[rid] = f"pool:{r['split']}"
    for r in raid_rows:
        rid = r["id"]
        comb_ids.append(rid)
        comb_texts.append(r["clean_text"])
        bucket_of[rid] = f"raid:{r['split']}"

    if len(comb_ids) >= 2:
        for id_a, id_b, jac in find_near_duplicates(
            comb_ids, comb_texts, threshold=jaccard_threshold, seed=seed
        ):
            ba, bb = bucket_of[id_a], bucket_of[id_b]
            if ba.startswith("pool:") and bb.startswith("pool:"):
                raise ValueError(
                    f"near-duplicate inside calibration_pool ({ba} vs {bb}, jaccard={jac}): {id_a} <-> {id_b}"
                )
            if ba == bb or {ba, bb} == {"raid:test", "raid:paraphrase_test"}:
                continue
            raise ValueError(
                f"cross-split near-duplicate detected ({ba} vs {bb}, jaccard={jac}): {id_a} <-> {id_b}"
            )

    # 4. External strata (academic_stem, student_l2) vs legacy data/raid_sample.jsonl check.
    if legacy_raid_texts:
        ext_rows = [r for r in cal_pool if r["stratum"] in ("academic_stem", "student_l2")]
        if ext_rows:
            _, drop_leg, _ = deduplicate_against_reference(
                ext_rows, legacy_raid_texts, threshold=jaccard_threshold, seed=seed
            )
            if drop_leg:
                raise ValueError(
                    f"academic_stem/student_l2 overlaps legacy raid_sample.jsonl on {drop_leg} doc(s)"
                )

    return {
        "cross_split_source_overlaps": 0,
        "calibration_pool_internal_near_duplicates": 0,
        "cross_split_near_duplicates": 0,
        "academic_vs_raid_near_duplicates": 0,
        "ellipse_prompt_overlap": 0,
    }


# ---------------------------------------------------------------------------
# Network fetchers (HTTP Range requests for RAID, HF rows API, GitHub raw)
# ---------------------------------------------------------------------------


def _http_request(url: str, *, method: str = "GET", byte_range: tuple[int, int] | None = None, timeout: int = 60) -> tuple[bytes, dict]:
    if not url.startswith("https://"):
        raise ValueError(f"only https:// URLs are permitted, got {url!r}")
    headers = {"User-Agent": USER_AGENT}
    max_bytes: int | None = None
    if byte_range is not None:
        lo_b, hi_b = byte_range
        if lo_b < 0 or hi_b < lo_b:
            raise ValueError(f"invalid byte_range: {byte_range}")
        headers["Range"] = f"bytes={lo_b}-{hi_b}"
        max_bytes = hi_b - lo_b + 1
    req = urllib.request.Request(url, method=method, headers=headers)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if byte_range is not None and r.status != 206:
                    raise RuntimeError(
                        f"expected HTTP 206 Partial Content for Range request, got {r.status} from {url}"
                    )
                if method == "HEAD":
                    body = b""
                elif max_bytes is not None:
                    body = r.read(max_bytes)
                else:
                    body = r.read()
                return body, dict(r.headers.items())
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 10))
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"HTTP failed after retries: {url}")


def _content_length(
    url: str,
    *,
    expected_bytes: int | None = None,
    expected_etag: str | None = None,
) -> int:
    _, headers = _http_request(url, method="HEAD", timeout=20)
    hdrs = {k.lower(): v for k, v in headers.items()}
    cl = hdrs.get("content-length")
    if not cl or int(cl) <= 0:
        raise RuntimeError(f"missing Content-Length for {url}")
    size = int(cl)
    if expected_bytes is not None and size != expected_bytes:
        raise RuntimeError(f"Content-Length drift for {url}: got {size}, expected {expected_bytes}")
    if expected_etag is not None:
        etag = hdrs.get("etag")
        if etag and etag != expected_etag:
            raise RuntimeError(f"ETag drift for {url}: got {etag!r}, expected {expected_etag!r}")
    return size


def _fetch_raid_chunk(url: str, total_bytes: int, offset: int, span: int) -> list[dict]:
    start = max(0, min(offset, total_bytes - 1))
    end = min(start + span - 1, total_bytes - 1)
    body, _ = _http_request(url, byte_range=(start, end), timeout=60)
    return parse_raid_csv_chunk(body, at_line_start=(start == 0), is_eof=(end == total_bytes - 1))


def _locate_domain_bounds(url: str, total_bytes: int, n_probes: int = 64) -> dict[str, tuple[int, int]]:
    """Map [lo, hi] byte spans for every RAID domain using one parallel probe sweep."""
    span = 131_072
    step = max(total_bytes // n_probes, span)
    offsets = list(range(0, max(1, total_bytes - span), step))
    seen: dict[str, list[int]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [(off, pool.submit(_fetch_raid_chunk, url, total_bytes, off, span)) for off in offsets]
        for off, fut in futs:
            for r in fut.result():
                seen[r["domain"]].append(off)
    bounds: dict[str, tuple[int, int]] = {}
    for d in ALL_RAID_DOMAIN_ORDER:
        if d not in seen:
            continue
        lo = max(0, min(seen[d]) - step)
        hi = min(total_bytes, max(seen[d]) + step)
        bounds[d] = (lo, hi)
    return bounds


def _probe_and_harvest(
    url: str,
    total_bytes: int,
    lo: int,
    hi: int,
    n_probes: int,
    probe_span: int,
    *,
    domain: str,
    wanted_models: set[str],
    wanted_attacks: set[str],
    max_workers: int = 12,
) -> tuple[dict[tuple[str, str], list[int]], dict[tuple[str, str], list[dict]]]:
    """Probe evenly spaced byte offsets in parallel, returning hit offsets and harvested rows."""
    step = max((hi - lo) // n_probes, probe_span)
    offsets = list(range(lo, max(lo + 1, hi - probe_span), step))[:n_probes]
    hit_offsets: dict[tuple[str, str], list[int]] = defaultdict(list)
    harvested: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [(off, pool.submit(_fetch_raid_chunk, url, total_bytes, off, probe_span)) for off in offsets]
        for off, fut in futs:
            for r in fut.result():
                if r["domain"] != domain:
                    continue
                key = (r["attack"], r["model"])
                hit_offsets[key].append(off)
                if r["attack"] in wanted_attacks and r["model"] in wanted_models:
                    harvested[key].append(r)
    return {k: sorted(set(v)) for k, v in hit_offsets.items()}, harvested


def fetch_raid_sources(
    *,
    general_target_per_domain: int = 330,
    clean_human_per_domain: int = 210,
    clean_ai_per_model_domain: int = 35,
    non_para_human_per_atk_domain: int = 8,
    non_para_ai_per_model_atk_domain: int = 3,
    para_human_per_domain: int = 120,
    para_ai_per_model_domain: int = 20,
    seed: int = SEED,
    force: bool = False,
) -> list[dict]:
    """Fetch raw RAID rows across all 6 English prose domains using parallel HTTP Range reads."""
    cache = SOURCES_DIR / "raid_raw_candidates.jsonl"
    if cache.exists() and not force:
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"[raid] loaded cached raw candidates ({len(rows)} rows) from {cache}")
        return rows

    rng = random.Random(seed)
    wanted_models = {"human", *CHAT_MODELS}

    def _add_rows(
        recs: list[dict],
        domain: str,
        attack: str,
        model: str,
        cap: int,
        bucket: list[dict],
        seen_ids: set[str],
        used_src: set[str],
        unique_src: bool,
    ) -> None:
        for r in recs:
            if len(bucket) >= cap:
                return
            if r["domain"] != domain or r["attack"] != attack or r["model"] != model:
                continue
            if r["id"] in seen_ids:
                continue
            if unique_src and r["source_id"] in used_src:
                continue
            if len(clean_text(r["generation"]).split()) < MIN_WORDS_RAID:
                continue
            seen_ids.add(r["id"])
            if unique_src:
                used_src.add(r["source_id"])
            bucket.append(
                {
                    "id": r["id"],
                    "source_id": r["source_id"],
                    "model": r["model"],
                    "decoding": r["decoding"],
                    "attack": r["attack"],
                    "domain": r["domain"],
                    "generation": r["generation"],
                }
            )

    def _expand_bucket(
        url: str,
        total_bytes: int,
        dom_lo: int,
        dom_hi: int,
        seed_offsets: list[int],
        initial_recs: list[dict],
        domain: str,
        attack: str,
        model: str,
        cap: int,
        seen_ids: set[str],
        unique_src: bool,
        span: int = 262_144,
        max_steps: int = 28,
    ) -> list[dict]:
        bucket: list[dict] = []
        used_src: set[str] = set()
        _add_rows(initial_recs, domain, attack, model, cap, bucket, seen_ids, used_src, unique_src)
        if len(bucket) >= cap:
            return bucket

        tried: set[int] = set()
        queue = list(seed_offsets)
        rng.shuffle(queue)
        steps = 0
        while len(bucket) < cap and steps < max_steps:
            batch_offs: list[int] = []
            while len(batch_offs) < 4 and steps + len(batch_offs) < max_steps:
                if queue:
                    raw_off = queue.pop(0)
                elif seed_offsets:
                    base = rng.choice(seed_offsets)
                    delta = rng.choice((-1, 1)) * (steps + len(batch_offs) + 1) * span
                    raw_off = max(dom_lo, min(dom_hi - span, base + delta))
                else:
                    raw_off = rng.randrange(dom_lo, max(dom_lo + 1, dom_hi - span))
                aligned = (raw_off // 65_536) * 65_536
                if aligned in tried:
                    steps += 1
                    continue
                tried.add(aligned)
                batch_offs.append(aligned)
            if not batch_offs:
                break
            with ThreadPoolExecutor(max_workers=len(batch_offs)) as pool:
                futs = [(off, pool.submit(_fetch_raid_chunk, url, total_bytes, off, span)) for off in batch_offs]
                for off, fut in futs:
                    recs = fut.result()
                    before = len(bucket)
                    _add_rows(recs, domain, attack, model, cap, bucket, seen_ids, used_src, unique_src)
                    if len(bucket) > before and len(bucket) < cap:
                        for nxt in (off + span, off - span):
                            na = (nxt // 65_536) * 65_536
                            if dom_lo <= nxt < dom_hi and na not in tried:
                                queue.append(nxt)
            steps += len(batch_offs)
        return bucket

    # Stage 1: clean (attack='none') rows from train_none.csv (cached independently).
    none_cache = SOURCES_DIR / "raid_none_raw.jsonl"
    if none_cache.exists() and not force:
        none_rows = [json.loads(line) for line in none_cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"[raid:none] loaded cached {len(none_rows)} rows from {none_cache}")
    else:
        none_rows = []
        none_seen: set[str] = set()
        none_total = _content_length(
            RAID_TRAIN_NONE_URL,
            expected_bytes=RAID_TRAIN_NONE_BYTES,
            expected_etag=RAID_TRAIN_NONE_ETAG,
        )
        print(f"[raid:none] mapping domain bounds in train_none.csv ({none_total / 1e6:.1f} MB)...", flush=True)
        none_bounds = _locate_domain_bounds(RAID_TRAIN_NONE_URL, none_total, n_probes=64)
        for dom in RAID_DOMAINS:
            if dom not in none_bounds:
                raise RuntimeError(f"domain {dom!r} not found in train_none.csv bounds: {sorted(none_bounds)}")
            lo, hi = none_bounds[dom]
            hit_map, harv = _probe_and_harvest(
                RAID_TRAIN_NONE_URL,
                none_total,
                lo,
                hi,
                n_probes=96,
                probe_span=65_536,
                domain=dom,
                wanted_models=wanted_models,
                wanted_attacks={"none"},
            )
            h_need = (general_target_per_domain if dom in GENERAL_DOMAINS else 0) + clean_human_per_domain
            h_rows = _expand_bucket(
                RAID_TRAIN_NONE_URL,
                none_total,
                lo,
                hi,
                hit_map.get(("none", "human"), []),
                harv.get(("none", "human"), []),
                dom,
                "none",
                "human",
                h_need,
                none_seen,
                True,
                span=524_288,
                max_steps=40,
            )
            none_rows.extend(h_rows)
            ai_cnt = 0
            for m in CHAT_MODELS:
                m_rows = _expand_bucket(
                    RAID_TRAIN_NONE_URL,
                    none_total,
                    lo,
                    hi,
                    hit_map.get(("none", m), []),
                    harv.get(("none", m), []),
                    dom,
                    "none",
                    m,
                    clean_ai_per_model_domain,
                    none_seen,
                    False,
                    span=196_608,
                    max_steps=16,
                )
                none_rows.extend(m_rows)
                ai_cnt += len(m_rows)
            print(
                f"  [raid:none] {dom} ({lo/1e6:.0f}-{hi/1e6:.0f} MB): "
                f"human={len(h_rows)}/{h_need}, ai={ai_cnt}/{clean_ai_per_model_domain * len(CHAT_MODELS)}",
                flush=True,
            )
            if len(h_rows) < (general_target_per_domain if dom in GENERAL_DOMAINS else 100):
                raise RuntimeError(f"too few clean human rows fetched for {dom}: {len(h_rows)}/{h_need}")
        _write_text_atomic("\n".join(json.dumps(r) for r in none_rows) + "\n", none_cache)

    # Stage 2: non-paraphrase attacks + held-out paraphrase from train.csv (cached per domain).
    atk_rows: list[dict] = []
    seen_all = {r["id"] for r in none_rows}
    wanted_atks = {*NON_PARAPHRASE_ATTACKS, "paraphrase"}
    full_total: int | None = None
    full_bounds: dict[str, tuple[int, int]] | None = None

    for dom in RAID_DOMAINS:
        dom_cache = SOURCES_DIR / f"raid_attacks_{dom}.jsonl"
        if dom_cache.exists() and not force:
            d_rows = [json.loads(line) for line in dom_cache.read_text(encoding="utf-8").splitlines() if line.strip()]
            for r in d_rows:
                seen_all.add(r["id"])
            atk_rows.extend(d_rows)
            print(f"  [raid:attacks] {dom}: loaded cached {len(d_rows)} rows", flush=True)
            continue

        if full_total is None or full_bounds is None:
            full_total = _content_length(RAID_TRAIN_CSV_URL, expected_bytes=RAID_TRAIN_CSV_BYTES)
            print(f"[raid:attacks] mapping domain bounds in train.csv ({full_total / 1e9:.2f} GB)...", flush=True)
            full_bounds = _locate_domain_bounds(RAID_TRAIN_CSV_URL, full_total, n_probes=64)
        if dom not in full_bounds:
            raise RuntimeError(f"domain {dom!r} not found in train.csv bounds: {sorted(full_bounds)}")
        lo, hi = full_bounds[dom]
        hit_map, harv = _probe_and_harvest(
            RAID_TRAIN_CSV_URL,
            full_total,
            lo,
            hi,
            n_probes=240,
            probe_span=49_152,
            domain=dom,
            wanted_models=wanted_models,
            wanted_attacks=wanted_atks,
        )
        d_rows = []
        dom_adv = dom_para = 0
        # For any attack missing a human hit, run at most one narrow follow-up sweep near human blocks.
        human_offs = sorted({o for (a, m), offs in hit_map.items() if m == "human" for o in offs})
        did_human_sweep = False
        for atk in (*NON_PARAPHRASE_ATTACKS, "paraphrase"):
            is_para = atk == "paraphrase"
            h_cap = para_human_per_domain if is_para else non_para_human_per_atk_domain
            a_cap = para_ai_per_model_domain if is_para else non_para_ai_per_model_atk_domain
            h_seeds = hit_map.get((atk, "human"), [])
            if not h_seeds and human_offs and not did_human_sweep:
                did_human_sweep = True
                h_lo = max(lo, min(human_offs) - 10_000_000)
                h_hi = min(hi, max(human_offs) + 10_000_000)
                sub_hits, sub_harv = _probe_and_harvest(
                    RAID_TRAIN_CSV_URL,
                    full_total,
                    h_lo,
                    h_hi,
                    n_probes=32,
                    probe_span=32_768,
                    domain=dom,
                    wanted_models={"human"},
                    wanted_attacks=wanted_atks,
                )
                for sk, sv in sub_hits.items():
                    hit_map[sk] = sorted(set(hit_map.get(sk, []) + sv))
                for sk, sr in sub_harv.items():
                    harv[sk].extend(sr)
                h_seeds = hit_map.get((atk, "human"), [])

            h_rows = _expand_bucket(
                RAID_TRAIN_CSV_URL,
                full_total,
                lo,
                hi,
                h_seeds,
                harv.get((atk, "human"), []),
                dom,
                atk,
                "human",
                h_cap,
                seen_all,
                True,
                span=262_144 if is_para else 131_072,
                max_steps=20 if is_para else 6,
            )
            d_rows.extend(h_rows)
            if is_para:
                dom_para += len(h_rows)
            else:
                dom_adv += len(h_rows)

            for m in CHAT_MODELS:
                m_rows = _expand_bucket(
                    RAID_TRAIN_CSV_URL,
                    full_total,
                    lo,
                    hi,
                    hit_map.get((atk, m), []),
                    harv.get((atk, m), []),
                    dom,
                    atk,
                    m,
                    a_cap,
                    seen_all,
                    False,
                    span=131_072,
                    max_steps=10 if is_para else 4,
                )
                d_rows.extend(m_rows)
                if is_para:
                    dom_para += len(m_rows)
                else:
                    dom_adv += len(m_rows)
        _write_text_atomic("\n".join(json.dumps(r) for r in d_rows) + "\n", dom_cache)
        atk_rows.extend(d_rows)
        print(f"  [raid:attacks] {dom}: non_para={dom_adv}, paraphrase={dom_para}", flush=True)

    collected = none_rows + atk_rows
    _write_text_atomic("\n".join(json.dumps(r) for r in collected) + "\n", cache)
    print(f"[raid] cached {len(collected)} raw candidates -> {cache}")
    return collected


def fetch_pubmed_candidates(
    target: int = 800, *, seed: int = SEED, force: bool = False, cache_dir: Path = SOURCES_DIR
) -> list[dict]:
    """Fetch pre-2019 PubMedQA pqa_unlabeled biomedical abstracts (MIT)."""
    cache = cache_dir / "pubmed_unlabeled_candidates.jsonl"
    if cache.exists() and not force:
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) >= target:
            print(f"[pubmed] loaded cached candidates ({len(rows)} rows) from {cache}")
            return rows

    rng = random.Random(seed)
    rows: list[dict] = []
    seen_ids: set[str] = set()
    tried_offsets: set[int] = set()
    attempts = 0
    while len(rows) < target and attempts < 80:
        attempts += 1
        off = (rng.randrange(0, PUBMED_UNLABELED_ROWS - 100) // 100) * 100
        if off in tried_offsets:
            continue
        tried_offsets.add(off)
        page = _fetch_rows_polite("qiaojin/PubMedQA", "pqa_unlabeled", "train", off, 100)["rows"]
        rng.shuffle(page)
        per_page = 0
        for item in page:
            if len(rows) >= target or per_page >= 25:
                break
            row = item["row"]
            doc_id = f"pubmed_u:{row['pubid']}"
            if doc_id in seen_ids:
                continue
            contexts = (row.get("context") or {}).get("contexts") or []
            parts = [c for c in contexts if isinstance(c, str)]
            la = clean_text(row.get("long_answer"))
            if la:
                parts.append(la)
            raw = " ".join(parts)
            if not is_clean_prose(raw, min_words=MIN_WORDS_HUMAN):
                continue
            cleaned, meta = apply_step0_hygiene(raw)
            if meta["word_count"] < MIN_WORDS_HUMAN:
                continue
            seen_ids.add(doc_id)
            rows.append(
                {
                    "id": doc_id,
                    "stratum": "academic_stem",
                    "source": "qiaojin/PubMedQA:pqa_unlabeled",
                    "license": "MIT",
                    "domain": "pubmed_biomed",
                    "primary_category": "biomed",
                    "group_id": doc_id,
                    "year": None,
                    "month": None,
                    "clean_text": cleaned,
                    **meta,
                }
            )
            per_page += 1
    if len(rows) < target:
        raise RuntimeError(f"incomplete PubMedQA fetch: got {len(rows)}/{target}")
    _write_text_atomic("\n".join(json.dumps(r) for r in rows) + "\n", cache)
    print(f"[pubmed] cached {len(rows)} candidates -> {cache}")
    return rows


def _fetch_rows_polite(
    dataset: str, config: str, split: str, offset: int, length: int, *, revision: str | None = None
) -> dict:
    """Call HF datasets-server /rows with pacing and longer backoff on HTTP 429."""
    backoffs = (5, 12, 25, 45)
    for attempt in range(len(backoffs) + 1):
        time.sleep(0.55)
        try:
            return _fetch_rows(dataset, config, split, offset, length, revision=revision)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < len(backoffs):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                raw_wait = max(int(retry_after), backoffs[attempt]) if (retry_after and retry_after.isdigit()) else backoffs[attempt]
                wait = min(raw_wait, 120)
                print(f"  [hf-rows] 429 rate limit on {dataset}@{offset}; sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"unreachable polite fetch: {dataset}@{offset}")


def fetch_arxiv_candidates(
    per_year_per_domain: int = 85, *, seed: int = SEED, force: bool = False, cache_dir: Path = SOURCES_DIR
) -> list[dict]:
    """Fetch 2017-2021 arXiv abstracts (CC0) stratified evenly by year and CS vs non-CS."""
    cache = cache_dir / "arxiv_2017_2021_candidates.jsonl"
    needed_total = per_year_per_domain * 2 * len(ARXIV_YEARS)
    if cache.exists() and not force:
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) >= needed_total:
            print(f"[arxiv] loaded cached candidates ({len(rows)} rows) from {cache}")
            return rows

    rng = random.Random(seed)
    rows: list[dict] = []
    seen_ids: set[str] = set()

    for year in ARXIV_YEARS:
        yr_cache = cache_dir / f"arxiv_{year}.jsonl"
        if yr_cache.exists() and not force:
            yr_rows = [json.loads(line) for line in yr_cache.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(yr_rows) >= per_year_per_domain * 2:
                for r in yr_rows:
                    seen_ids.add(r["id"])
                rows.extend(yr_rows)
                print(f"  [arxiv] {year}: loaded cached {len(yr_rows)} rows", flush=True)
                continue

        lo, hi = ARXIV_YEAR_OFFSETS[year]
        counts = {"arxiv_cs": 0, "arxiv_non_cs": 0}
        yr_rows = []
        # Sweep 48 evenly spaced offset buckets across the year to cover all 12 months.
        buckets = list(range(lo, hi - 100, max((hi - lo) // 48, 100)))
        rng.shuffle(buckets)
        for off in buckets:
            if counts["arxiv_cs"] >= per_year_per_domain and counts["arxiv_non_cs"] >= per_year_per_domain:
                break
            page = _fetch_rows_polite("gfissore/arxiv-abstracts-2021", "default", "train", off, 100)["rows"]
            rng.shuffle(page)
            taken_cs = taken_non = 0
            for item in page:
                row = item["row"]
                aid = str(row.get("id", "")).strip()
                ym = parse_arxiv_year_month(aid)
                if ym is None or ym[0] != year:
                    continue
                primary = _primary_arxiv_category(row.get("categories"))
                dom = "arxiv_cs" if primary.startswith("cs.") else "arxiv_non_cs"
                if counts[dom] >= per_year_per_domain:
                    continue
                if dom == "arxiv_cs" and taken_cs >= 9:
                    continue
                if dom == "arxiv_non_cs" and taken_non >= 9:
                    continue
                doc_id = f"arxiv:{aid}"
                if doc_id in seen_ids:
                    continue
                raw = row.get("abstract")
                if not is_clean_prose(raw, min_words=MIN_WORDS_HUMAN):
                    continue
                cleaned, meta = apply_step0_hygiene(raw)
                if meta["word_count"] < MIN_WORDS_HUMAN:
                    continue
                seen_ids.add(doc_id)
                yr_rows.append(
                    {
                        "id": doc_id,
                        "stratum": "academic_stem",
                        "source": "gfissore/arxiv-abstracts-2021",
                        "license": "CC0-1.0",
                        "domain": dom,
                        "primary_category": primary,
                        "group_id": doc_id,
                        "year": ym[0],
                        "month": ym[1],
                        "clean_text": cleaned,
                        **meta,
                    }
                )
                counts[dom] += 1
                if dom == "arxiv_cs":
                    taken_cs += 1
                else:
                    taken_non += 1
        if counts["arxiv_cs"] < per_year_per_domain or counts["arxiv_non_cs"] < per_year_per_domain:
            raise RuntimeError(f"incomplete arXiv fetch for {year}: {counts}")
        _write_text_atomic("\n".join(json.dumps(r) for r in yr_rows) + "\n", yr_cache)
        rows.extend(yr_rows)
        print(f"  [arxiv] {year}: {counts}", flush=True)

    _write_text_atomic("\n".join(json.dumps(r) for r in rows) + "\n", cache)
    print(f"[arxiv] cached {len(rows)} candidates -> {cache}")
    return rows


def fetch_ellipse_candidates(*, force: bool = False) -> tuple[list[dict], dict[str, int]]:
    """Download and clean ELLIPSE_Final_github_train.csv (CC BY 4.0, pre-Nov-2022 ELL essays)."""
    csv_cache = SOURCES_DIR / "ellipse_train.csv"
    if not csv_cache.exists() or force:
        print(f"[ellipse] downloading {ELLIPSE_TRAIN_URL}...")
        body, _ = _http_request(ELLIPSE_TRAIN_URL, timeout=120)
        _write_text_atomic(body.decode("utf-8-sig", errors="replace"), csv_cache)
    else:
        print(f"[ellipse] loaded cached CSV {csv_cache}")

    rows: list[dict] = []
    seen_ids: set[str] = set()
    total_raw = 0
    dropped_anon = 0
    dropped_short = 0

    with csv_cache.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            total_raw += 1
            raw_id = str(rec.get("text_id_kaggle") or total_raw).strip()
            doc_id = f"ellipse:{raw_id}"
            if doc_id in seen_ids:
                continue
            res, reason = _clean_ellipse_with_reason(rec.get("full_text"), min_words=MIN_WORDS_HUMAN)
            if res is None:
                if reason == "anon":
                    dropped_anon += 1
                else:
                    dropped_short += 1
                continue
            cleaned, meta = res
            prompt = clean_text(rec.get("prompt"))
            if not prompt:
                raise ValueError(f"ELLIPSE row {doc_id} has empty prompt")
            traits: dict[str, float | None] = {}
            for col in ELLIPSE_TRAIT_COLS:
                val = str(rec.get(col, "")).strip()
                try:
                    num = float(val) if val else None
                    traits[col.lower()] = num if (num is not None and math.isfinite(num)) else None
                except ValueError:
                    traits[col.lower()] = None
            seen_ids.add(doc_id)
            rows.append(
                {
                    "id": doc_id,
                    "stratum": "student_l2",
                    "source": "scrosseye/ELLIPSE-Corpus",
                    "license": "CC-BY-4.0",
                    "domain": "ellipse_ell",
                    "group_id": f"ellipse_prompt:{prompt}",
                    "prompt": prompt,
                    "grade": clean_text(rec.get("grade")) or None,
                    "proficiency_overall": traits["overall"],
                    "traits": traits,
                    "clean_text": cleaned,
                    **meta,
                }
            )
    stats = {
        "raw_rows": total_raw,
        "dropped_anon_placeholder": dropped_anon,
        "dropped_short_or_empty": dropped_short,
        "kept_before_dedup": len(rows),
    }
    print(f"[ellipse] {stats}")
    return rows, stats


# ---------------------------------------------------------------------------
# Assembly, manifest, and CLI
# ---------------------------------------------------------------------------


def _stratum_summary(rows: list[dict]) -> dict:
    by_split: dict[str, dict] = {}
    for sp in ("cal", "locked_ood_test"):
        sub = [r for r in rows if r["split"] == sp]
        n = len(sub)
        wc = [r["word_count"] for r in sub]
        by_split[sp] = {
            "n": n,
            "unique_groups": len({r["group_id"] for r in sub}),
            "cp95_upper_at_zero_fp": round(clopper_pearson_upper(0, n), 5) if n > 0 else None,
            "by_domain": dict(sorted(Counter(r["domain"] for r in sub).items())),
            "by_length_bin": dict(sorted(Counter(r["length_bin"] for r in sub).items())),
            "word_count_median": int(np.median(wc)) if wc else 0,
            "word_count_min": int(min(wc)) if wc else 0,
            "word_count_max": int(max(wc)) if wc else 0,
            "hygiene_notice_count": sum(1 for r in sub if r["hygiene_notice"]),
        }
    extra: dict = {}
    years = [r["year"] for r in rows if r.get("year") is not None]
    if years:
        extra["arxiv_by_year"] = dict(sorted(Counter(years).items()))
        extra["arxiv_distinct_year_months"] = len(
            {(r["year"], r["month"]) for r in rows if r.get("year") is not None and r.get("month") is not None}
        )
    prompts = [r["prompt"] for r in rows if r.get("prompt")]
    if prompts:
        extra["ellipse_total_prompts"] = len(set(prompts))
        extra["ellipse_cal_prompts"] = len({r["prompt"] for r in rows if r["split"] == "cal"})
        extra["ellipse_ood_prompts"] = len({r["prompt"] for r in rows if r["split"] == "locked_ood_test"})
        scores = [r["proficiency_overall"] for r in rows if r.get("proficiency_overall") is not None]
        if scores:
            extra["ellipse_overall_distribution"] = dict(sorted(Counter(str(s) for s in scores).items()))
    return {"total_n": len(rows), "splits": by_split, **extra}


def build_all(*, seed: int = SEED, force_fetch: bool = False) -> dict:
    """Fetch, clean, MinHash-deduplicate, split, verify, and atomically persist AD-14 pools."""
    rng = random.Random(seed)
    legacy_raid_texts: list[str] = []
    if LEGACY_RAID_PATH.exists():
        legacy_df = pd.read_json(LEGACY_RAID_PATH, lines=True)
        legacy_raid_texts = [hygiene.clean_hygiene(t).cleaned_text.strip() for t in legacy_df.generation]

    # 1. Fetch and hygiene-clean expanded RAID candidates.
    raid_raw = fetch_raid_sources(seed=seed, force=force_fetch)
    raid_cleaned: list[dict] = []
    for r in raid_raw:
        cleaned, meta = apply_step0_hygiene(r["generation"])
        if meta["word_count"] < MIN_WORDS_RAID:
            continue
        raid_cleaned.append(
            {
                "id": f"raid:{r['id']}",
                "raw_id": r["id"],
                "source_id": str(r["source_id"]),
                "model": r["model"],
                "y": int(r["model"] != "human"),
                "decoding": r["decoding"],
                "attack": r["attack"],
                "domain": r["domain"],
                "source": "liamdugan/raid",
                "license": "MIT",
                "clean_text": cleaned,
                **meta,
            }
        )

    # 2. Carve out General human calibration pool (280 unique source_ids per domain across 5 domains).
    gen_per_dom_cal = CAL_PER_STRATUM // len(GENERAL_DOMAINS)  # 200
    gen_per_dom_ood = OOD_PER_STRATUM // len(GENERAL_DOMAINS)  # 80
    gen_per_dom = gen_per_dom_cal + gen_per_dom_ood            # 280
    general_rows: list[dict] = []
    reserved_source_ids: set[str] = set()
    general_dedup_internal = 0
    for dom in GENERAL_DOMAINS:
        dom_cands = [
            r for r in raid_cleaned
            if r["domain"] == dom
            and r["model"] == "human"
            and r["attack"] == "none"
            and r["word_count"] >= MIN_WORDS_HUMAN
            and r["source_id"] not in reserved_source_ids
        ]
        rng.shuffle(dom_cands)
        # Keep first candidate per source_id, then MinHash-deduplicate against already kept General rows.
        uniq_src_cands: list[dict] = []
        seen_src: set[str] = set()
        for r in dom_cands:
            if r["source_id"] not in seen_src:
                seen_src.add(r["source_id"])
                uniq_src_cands.append(r)
        kept_dom, drop_prev, drop_int = deduplicate_against_reference(
            uniq_src_cands, [g["clean_text"] for g in general_rows], threshold=DEFAULT_JACCARD_THRESHOLD, seed=seed
        )
        general_dedup_internal += drop_prev + drop_int
        if len(kept_dom) < gen_per_dom:
            raise RuntimeError(f"insufficient clean General human docs for {dom}: {len(kept_dom)}/{gen_per_dom}")
        chosen = kept_dom[:gen_per_dom]
        for idx, r in enumerate(chosen):
            reserved_source_ids.add(r["source_id"])
            general_rows.append(
                {
                    "id": f"pool_gen:{r['raw_id']}",
                    "stratum": "general",
                    "split": "cal" if idx < gen_per_dom_cal else "locked_ood_test",
                    "source": "liamdugan/raid",
                    "license": "MIT",
                    "domain": dom,
                    "group_id": r["source_id"],
                    "clean_text": r["clean_text"],
                    "word_count": r["word_count"],
                    "length_bin": r["length_bin"],
                    "hygiene_anomaly_count": r["hygiene_anomaly_count"],
                    "hygiene_notice": r["hygiene_notice"],
                }
            )

    # 3. Split remaining expanded RAID strictly by source_id and remove near-dups vs General pool.
    raid_non_reserved, raid_drop_stats = split_raid_by_source_id(
        raid_cleaned, reserved_source_ids=reserved_source_ids, seed=seed
    )
    gen_texts = [r["clean_text"] for r in general_rows]
    # Drop any RAID row whose text near-duplicates a General calibration/OOD row (preserving internal attack pairs).
    gen_ref_prefixes = {text_prefix(t) for t in gen_texts if text_prefix(t)}
    raid_filtered: list[dict] = []
    raid_vs_gen_dropped = 0
    gen_id_set = {r["id"] for r in general_rows}
    g_pairs = find_near_duplicates(
        [r["id"] for r in general_rows] + [r["id"] for r in raid_non_reserved],
        gen_texts + [r["clean_text"] for r in raid_non_reserved],
        threshold=DEFAULT_JACCARD_THRESHOLD,
        seed=seed,
    )
    raid_hits_gen = {
        (b if a in gen_id_set else a)
        for a, b, _ in g_pairs
        if (a in gen_id_set) != (b in gen_id_set)
    }
    for r in raid_non_reserved:
        if r["id"] in raid_hits_gen or text_prefix(r["clean_text"]) in gen_ref_prefixes:
            raid_vs_gen_dropped += 1
            continue
        raid_filtered.append(r)

    raid_final, raid_cross_split_dups = _drop_cross_split_raid_near_dups(
        raid_filtered, threshold=DEFAULT_JACCARD_THRESHOLD, seed=seed
    )
    raid_drop_stats["dropped_near_dup_vs_general_pool"] = raid_vs_gen_dropped
    raid_drop_stats["dropped_cross_split_near_dup"] = raid_cross_split_dups

    all_raid_ref_texts = (
        [r["clean_text"] for r in raid_final]
        + gen_texts
        + legacy_raid_texts
    )

    # 4. Academic/STEM stratum: 700 PubMedQA (pqa_unlabeled) + 700 2017-2021 arXiv (70 CS + 70 non-CS/yr).
    pubmed_cands = fetch_pubmed_candidates(target=800, seed=seed, force=force_fetch)
    pubmed_kept, pub_drop_ref, pub_drop_int = deduplicate_against_reference(
        pubmed_cands, all_raid_ref_texts, threshold=DEFAULT_JACCARD_THRESHOLD, seed=seed
    )
    if len(pubmed_kept) < 700:
        raise RuntimeError(f"insufficient deduplicated PubMedQA docs: {len(pubmed_kept)}/700")
    rng.shuffle(pubmed_kept)
    pubmed_chosen = pubmed_kept[:700]
    for idx, r in enumerate(pubmed_chosen):
        r["split"] = "cal" if idx < 500 else "locked_ood_test"

    arxiv_cands = fetch_arxiv_candidates(per_year_per_domain=85, seed=seed, force=force_fetch)
    arxiv_ref = all_raid_ref_texts + [r["clean_text"] for r in pubmed_chosen]
    arxiv_kept, arx_drop_ref, arx_drop_int = deduplicate_against_reference(
        arxiv_cands, arxiv_ref, threshold=DEFAULT_JACCARD_THRESHOLD, seed=seed
    )
    arxiv_chosen: list[dict] = []
    for year in ARXIV_YEARS:
        for dom in ("arxiv_cs", "arxiv_non_cs"):
            sub = [r for r in arxiv_kept if r["year"] == year and r["domain"] == dom]
            if len(sub) < 70:
                raise RuntimeError(f"insufficient deduplicated arXiv docs for {year}/{dom}: {len(sub)}/70")
            rng.shuffle(sub)
            pick = sub[:70]
            for idx, r in enumerate(pick):
                r["split"] = "cal" if idx < 50 else "locked_ood_test"
            arxiv_chosen.extend(pick)
    academic_rows = pubmed_chosen + arxiv_chosen

    # 5. Student/L2 stratum: 1,400 ELLIPSE essays (CC BY 4.0), strictly prompt-grouped (1,000 cal + 400 OOD).
    ellipse_cands, ellipse_filter_stats = fetch_ellipse_candidates(force=force_fetch)
    ellipse_ref = arxiv_ref + [r["clean_text"] for r in arxiv_chosen]
    ellipse_kept, ell_drop_ref, ell_drop_int = deduplicate_against_reference(
        ellipse_cands, ellipse_ref, threshold=DEFAULT_JACCARD_THRESHOLD, seed=seed
    )
    ell_cal, ell_ood = split_by_prompt_budget(
        ellipse_kept, cal_target=CAL_PER_STRATUM, ood_target=OOD_PER_STRATUM, seed=seed
    )
    for r in ell_cal:
        r["split"] = "cal"
    for r in ell_ood:
        r["split"] = "locked_ood_test"
    student_rows = ell_cal + ell_ood

    cal_pool = academic_rows + student_rows + general_rows

    # 6. Hard-verify every leakage and near-duplicate invariant using an independent LSH seed.
    invariants = verify_pool_invariants(
        cal_pool,
        raid_final,
        legacy_raid_texts=legacy_raid_texts,
        jaccard_threshold=DEFAULT_JACCARD_THRESHOLD,
        seed=seed + 999,
    )

    _write_text_atomic("\n".join(json.dumps(r, allow_nan=False) for r in cal_pool) + "\n", CAL_POOL_OUT)
    _write_text_atomic("\n".join(json.dumps(r, allow_nan=False) for r in raid_final) + "\n", RAID_EXPANDED_OUT)

    cal_sha = compute_corpus_sha256([r["id"] for r in cal_pool], [r["clean_text"] for r in cal_pool])
    raid_sha = compute_corpus_sha256([r["id"] for r in raid_final], [r["clean_text"] for r in raid_final])

    # Build RAID summary breakdown (including per-class domain counts for self-contained auditability).
    raid_by_split: dict[str, dict] = {}
    for sp in ("train", "val_cal", "test", "paraphrase_test"):
        sub = [r for r in raid_final if r["split"] == sp]
        raid_by_split[sp] = {
            "n": len(sub),
            "human_n": sum(1 for r in sub if r["y"] == 0),
            "ai_n": sum(1 for r in sub if r["y"] == 1),
            "unique_source_ids": len({r["source_id"] for r in sub}),
            "by_domain": dict(sorted(Counter(r["domain"] for r in sub).items())),
            "by_domain_human": dict(sorted(Counter(r["domain"] for r in sub if r["y"] == 0).items())),
            "by_domain_ai": dict(sorted(Counter(r["domain"] for r in sub if r["y"] == 1).items())),
            "by_attack": dict(sorted(Counter(r["attack"] for r in sub).items())),
            "by_model": dict(sorted(Counter(r["model"] for r in sub).items())),
            "hygiene_notice_count": sum(1 for r in sub if r["hygiene_notice"]),
        }

    manifest = {
        "ticket": "AD-14",
        "seed": seed,
        "hygiene_applied": True,
        "dataset_revisions": dict(DATASET_REVISIONS),
        "source_artifacts": {
            "raid_train_csv_lfs_sha256": RAID_TRAIN_CSV_LFS_SHA256,
            "raid_train_csv_bytes": RAID_TRAIN_CSV_BYTES,
            "raid_train_none_etag": RAID_TRAIN_NONE_ETAG,
            "raid_train_none_bytes": RAID_TRAIN_NONE_BYTES,
        },
        "minhash_config": {
            "shingle_k": 5,
            "num_perm": 128,
            "num_bands": 32,
            "rows_per_band": 4,
            "prime": MINHASH_PRIME,
            "exact_jaccard_threshold": DEFAULT_JACCARD_THRESHOLD,
        },
        "outputs": {
            "calibration_pool": {
                "path": str(CAL_POOL_OUT.relative_to(ROOT)),
                "rows": len(cal_pool),
                "corpus_sha256": cal_sha,
            },
            "raid_expanded": {
                "path": str(RAID_EXPANDED_OUT.relative_to(ROOT)),
                "rows": len(raid_final),
                "corpus_sha256": raid_sha,
            },
        },
        "invariants": invariants,
        "dedup_stats": {
            "general_internal_dropped": general_dedup_internal,
            "pubmed_dropped_vs_raid": pub_drop_ref,
            "pubmed_dropped_internal": pub_drop_int,
            "arxiv_dropped_vs_raid_or_pubmed": arx_drop_ref,
            "arxiv_dropped_internal": arx_drop_int,
            "ellipse_filter": ellipse_filter_stats,
            "ellipse_dropped_vs_other_strata": ell_drop_ref,
            "ellipse_dropped_internal": ell_drop_int,
            "raid_drops": raid_drop_stats,
            "legacy_raid_reference_docs": len(legacy_raid_texts),
        },
        "calibration_pool_strata": {
            "academic_stem": _stratum_summary(academic_rows),
            "student_l2": _stratum_summary(student_rows),
            "general": _stratum_summary(general_rows),
        },
        "raid_expanded_summary": {
            "total_n": len(raid_final),
            "unique_source_ids": len({r["source_id"] for r in raid_final}),
            "domains": list(RAID_DOMAINS),
            "non_paraphrase_attacks": list(NON_PARAPHRASE_ATTACKS),
            "splits": raid_by_split,
        },
        "licenses": DATASET_LICENSES,
    }
    _write_text_atomic(json.dumps(manifest, indent=2, allow_nan=False) + "\n", MANIFEST_OUT)
    print(f"[manifest] wrote {MANIFEST_OUT}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AD-14 expanded RAID and human calibration pools")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force-fetch", action="store_true", help="Re-download raw sources into data/v1_sources/")
    args = parser.parse_args()
    manifest = build_all(seed=args.seed, force_fetch=args.force_fetch)
    print(
        json.dumps(
            {
                "calibration_pool_rows": manifest["outputs"]["calibration_pool"]["rows"],
                "raid_expanded_rows": manifest["outputs"]["raid_expanded"]["rows"],
                "invariants": manifest["invariants"],
                "dedup_stats": manifest["dedup_stats"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
