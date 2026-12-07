"""Evaluate baselines 1-3 on clean pre-November-2022 human academic papers (AD-30).

Fetches 600 raw, un-tokenized pre-2022 human texts (300 PubMedQA EMNLP-2019 biomedical papers,
200 non-CS arXiv 2019-2021 abstracts, 100 CS arXiv 2019-2021 abstracts), enforces zero overlap
with RAID, scores all three baselines at their clean-RAID 1% and 5% FPR thresholds, reports
out-of-distribution false-positive rates plus linguistic error analysis, and runs a causal
78-column newline-wrapping ablation on DistilRoBERTa.

Caches: data/pre2022_human.jsonl, data/pre2022_human_scores.parquet.
Output: results/pre2022_human_eval.json.
"""
from collections import Counter
import gc
import json
import random
import re
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from baseline_binoculars import OBSERVER, PERFORMER, binoculars
from baseline_ppl import DEVICE, FEATURES, ROOT, SEED, features, threshold_at_fpr
from train_roberta import score as roberta_score

ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET_REVISIONS: dict[str, str] = {
    "liamdugan/raid": "865cac74188466cb0c3b7574a10204007b57a459",
    "qiaojin/PubMedQA": "9001f2853fb87cab8d220904e0de81ac6973b318",
    "gfissore/arxiv-abstracts-2021": "e4c5fbd4dec8e46a5dc869216fe1c94cc585757a",
    "scrosseye/ELLIPSE-Corpus": "710963bbf1acf23a28e40643d9f937d06f047dd4",
}
RAID_PATH = ROOT / "data" / "raid_sample.jsonl"
DATA_OUT = ROOT / "data" / "pre2022_human.jsonl"
SCORES_CACHE = ROOT / "data" / "pre2022_human_scores.parquet"
RESULTS_OUT = ROOT / "results" / "pre2022_human_eval.json"

MIN_WORDS = 80
TARGET_COUNTS = {"pubmed_biomed": 300, "arxiv_non_cs": 200, "arxiv_cs": 100}
REQUIRED_DATA_COLS = {"id", "source", "domain", "primary_category", "title", "text"}
REQUIRED_SCORE_COLS = {
    "id",
    "domain",
    "primary_category",
    "word_count",
    "sent_count",
    "mean_sent_len",
    "sent_len_cv",
    "mattr_50",
    "ai_cliche_count",
    *FEATURES,
    "ppl_lr",
    "binoculars",
    "distilroberta",
    "distilroberta_wrapped78",
}

# Excess academic vocabulary flagged by Liang et al. (2024) and Kobak et al. (2024/2025).
AI_CLICHE_RE = re.compile(
    r"\b(?:delv(?:e|es|ed|ing)|intricate(?:ly)?|pivotal|meticulous(?:ly)?|"
    r"groundbreaking|tapestry|testament|showcas(?:e|es|ed|ing)|"
    r"underscor(?:e|es|ed|ing)|bolster(?:s|ed|ing)?|invaluable|realms?|"
    r"crucial(?:ly)?|leverag(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
ARXIV_ID_RE = re.compile(r"^(\d{2})(\d{2})\.\d+(?:v\d+)?$")
PRETOKENIZED_PUNCT_RE = re.compile(r"\s[,.!?;:]")
ANON_TOKEN_RE = re.compile(r"@[A-Z]{3,}\d*")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def clean_text(text: str | None) -> str:
    """Unwrap hard line breaks and collapse whitespace without altering punctuation."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def text_prefix(text: str | None, n: int = 120) -> str:
    return clean_text(text).lower()[:n]


def is_clean_prose(text: str | None, min_words: int = MIN_WORDS) -> bool:
    t = clean_text(text)
    if len(t.split()) < min_words:
        return False
    if "$" in t or "\\" in t:
        return False
    if PRETOKENIZED_PUNCT_RE.search(t) or ANON_TOKEN_RE.search(t):
        return False
    return True


def is_pre2022_arxiv_id(arxiv_id: str) -> bool:
    """True for modern YYMM.NNNNN arXiv IDs submitted strictly before November 2022."""
    m = ARXIV_ID_RE.match(str(arxiv_id).strip())
    if not m:
        return False
    yy, mm = int(m.group(1)), int(m.group(2))
    if not (1 <= mm <= 12):
        return False
    return (7 <= yy <= 21) or (yy == 22 and mm <= 10)


def mattr(words: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio (length-invariant lexical richness)."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    n = len(words)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(words)) / n
    counts = Counter(words[:window])
    unique = len(counts)
    total = unique / window
    for i in range(window, n):
        out_w, in_w = words[i - window], words[i]
        counts[out_w] -= 1
        if counts[out_w] == 0:
            del counts[out_w]
            unique -= 1
        if counts[in_w] == 0:
            unique += 1
        counts[in_w] += 1
        total += unique / window
    return total / (n - window + 1)


def linguistic_features(text: str) -> dict:
    t = clean_text(text)
    words = WORD_RE.findall(t.lower())
    sent_lens = [n for s in SENT_SPLIT_RE.split(t) if (n := len(WORD_RE.findall(s))) >= 2]
    mean_len = float(np.mean(sent_lens)) if sent_lens else 0.0
    cv_len = float(np.std(sent_lens) / mean_len) if len(sent_lens) > 1 and mean_len > 0 else 0.0
    return {
        "word_count": len(words),
        "sent_count": len(sent_lens),
        "mean_sent_len": round(mean_len, 2),
        "sent_len_cv": round(cv_len, 4),
        "mattr_50": round(mattr(words, window=50), 4),
        "ai_cliche_count": len(AI_CLICHE_RE.findall(t)),
    }


def threshold_at_fpr_exact(y, score, max_fpr: float = 0.05) -> tuple[float, float, float]:
    """Lowest threshold whose FPR stays <= max_fpr without dropping flat-ROC intermediates."""
    fpr, tpr, thr = roc_curve(y, score, drop_intermediate=False)
    idx = np.flatnonzero(fpr <= max_fpr)[-1]
    return float(thr[idx]), float(tpr[idx]), float(fpr[idx])


def _primary_arxiv_category(cats) -> str:
    if isinstance(cats, str):
        parts = cats.split()
        return parts[0] if parts else "unknown"
    if isinstance(cats, list) and cats and isinstance(cats[0], str):
        parts = cats[0].split()
        return parts[0] if parts else "unknown"
    return "unknown"


def _fetch_rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int,
    *,
    revision: str | None = None,
) -> dict:
    rev = DATASET_REVISIONS.get(dataset) if revision is None else revision
    if not rev:
        raise ValueError(f"unpinned dataset fetch: {dataset!r} has no pinned revision")
    q = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "revision": rev,
            "offset": offset,
            "length": length,
        }
    )
    req = urllib.request.Request(f"{ROWS_API}?{q}", headers={"User-Agent": "ai-detector-paper/0.6"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                x_rev = r.headers.get("X-Revision")
                if x_rev and x_rev != rev:
                    raise RuntimeError(f"revision mismatch for {dataset}: got {x_rev!r}, expected {rev!r}")
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"unreachable: {dataset}@{offset}")


def _validate_cached_corpus(df: pd.DataFrame, raid_prefixes: set[str]) -> None:
    missing = REQUIRED_DATA_COLS - set(df.columns)
    if missing:
        raise ValueError(f"cached corpus missing columns: {sorted(missing)}")
    if not df["id"].is_unique:
        raise ValueError("cached corpus contains duplicate document IDs")
    actual_counts = {str(k): int(v) for k, v in df["domain"].value_counts().items()}
    if actual_counts != TARGET_COUNTS:
        raise ValueError(f"cached domain counts {actual_counts} != expected {TARGET_COUNTS}")
    leaks = [r_id for r_id, txt in zip(df["id"], df["text"]) if text_prefix(txt) in raid_prefixes]
    if leaks:
        raise ValueError(f"cached corpus overlaps current RAID sample on {len(leaks)} doc(s): {leaks[:3]}")


def fetch_pre2022() -> tuple[pd.DataFrame, int | None]:
    """Fetch or load 600 pre-2022 human academic texts with verified zero overlap against RAID.

    Returns (df, overlap_skipped_during_fetch), where the second value is None on verified cache load.
    """
    raid = pd.read_json(RAID_PATH, lines=True)
    raid_prefixes = {text_prefix(t) for t in raid.generation}

    if DATA_OUT.exists():
        df = pd.read_json(DATA_OUT, lines=True)
        _validate_cached_corpus(df, raid_prefixes)
        return df, None

    rng = random.Random(SEED)
    rows, seen_ids, seen_prefixes = [], set(), set()
    overlap_skipped = 0

    # 1. PubMedQA (EMNLP 2019, strictly pre-2019 peer-reviewed biomedical papers).
    pqa_offsets = list(range(0, 1000, 100))
    rng.shuffle(pqa_offsets)
    pubmed_n = 0
    for off in pqa_offsets:
        if pubmed_n >= TARGET_COUNTS["pubmed_biomed"]:
            break
        page = _fetch_rows("qiaojin/PubMedQA", "pqa_labeled", "train", off, 100)["rows"]
        rng.shuffle(page)
        for item in page:
            if pubmed_n >= TARGET_COUNTS["pubmed_biomed"]:
                break
            row = item["row"]
            doc_id = f"pubmed:{row['pubid']}"
            contexts = row.get("context", {}).get("contexts") or []
            raw = " ".join(c for c in contexts if isinstance(c, str)) + " " + clean_text(row.get("long_answer"))
            text = clean_text(raw)
            pref = text_prefix(text)
            if doc_id in seen_ids or pref in seen_prefixes:
                continue
            if pref in raid_prefixes:
                overlap_skipped += 1
                continue
            if not is_clean_prose(text):
                continue
            seen_ids.add(doc_id)
            seen_prefixes.add(pref)
            rows.append(
                {
                    "id": doc_id,
                    "source": "qiaojin/PubMedQA:pqa_labeled",
                    "domain": "pubmed_biomed",
                    "primary_category": "biomed",
                    "title": clean_text(row.get("question")),
                    "text": text,
                }
            )
            pubmed_n += 1

    # 2. arXiv abstracts through 2021 (offsets 1.1M..1.99M cover modern 2019-2021 submissions).
    counts = {"arxiv_cs": 0, "arxiv_non_cs": 0}
    attempts = 0
    while (
        counts["arxiv_cs"] < TARGET_COUNTS["arxiv_cs"]
        or counts["arxiv_non_cs"] < TARGET_COUNTS["arxiv_non_cs"]
    ) and attempts < 80:
        attempts += 1
        off = rng.randrange(1_100_000, 1_990_000)
        page = _fetch_rows("gfissore/arxiv-abstracts-2021", "default", "train", off, 100)["rows"]
        rng.shuffle(page)
        for item in page:
            row = item["row"]
            aid = str(row.get("id", ""))
            if not is_pre2022_arxiv_id(aid):
                continue
            primary = _primary_arxiv_category(row.get("categories"))
            domain = "arxiv_cs" if primary.startswith("cs.") else "arxiv_non_cs"
            if counts[domain] >= TARGET_COUNTS[domain]:
                continue
            doc_id = f"arxiv:{aid}"
            text = clean_text(row.get("abstract"))
            pref = text_prefix(text)
            if doc_id in seen_ids or pref in seen_prefixes:
                continue
            if pref in raid_prefixes:
                overlap_skipped += 1
                continue
            if not is_clean_prose(text):
                continue
            seen_ids.add(doc_id)
            seen_prefixes.add(pref)
            rows.append(
                {
                    "id": doc_id,
                    "source": "gfissore/arxiv-abstracts-2021",
                    "domain": domain,
                    "primary_category": primary,
                    "title": clean_text(row.get("title")),
                    "text": text,
                }
            )
            counts[domain] += 1

    if (
        pubmed_n != TARGET_COUNTS["pubmed_biomed"]
        or counts["arxiv_cs"] != TARGET_COUNTS["arxiv_cs"]
        or counts["arxiv_non_cs"] != TARGET_COUNTS["arxiv_non_cs"]
    ):
        raise RuntimeError(f"incomplete pre-2022 fetch: pubmed={pubmed_n}, arxiv={counts}")

    df = pd.DataFrame(rows)
    _validate_cached_corpus(df, raid_prefixes)
    DATA_OUT.parent.mkdir(exist_ok=True)
    DATA_OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} pre-2022 human texts to {DATA_OUT} (raid overlaps skipped: {overlap_skipped})")
    return df, overlap_skipped


def _verify_baseline_parity(name: str, result_file: str, auroc: float, tpr1: float, fpr1: float) -> None:
    saved = json.loads((ROOT / "results" / result_file).read_text(encoding="utf-8"))
    if abs(auroc - saved["clean_auroc"]) >= 1e-4:
        raise ValueError(f"{name} clean AUROC drift: {auroc:.6f} vs saved {saved['clean_auroc']:.6f}")
    if abs(tpr1 - saved["clean_tpr_at_1pct_fpr"]) >= 1e-4 or abs(fpr1 - saved["clean_fpr_at_threshold"]) >= 1e-4:
        raise ValueError(
            f"{name} 1% operating point drift: ({tpr1:.4f}, {fpr1:.4f}) vs "
            f"({saved['clean_tpr_at_1pct_fpr']:.4f}, {saved['clean_fpr_at_threshold']:.4f})"
        )


def load_raid_models_and_thresholds():
    """Rebuild the exact clean-RAID split and 1% / 5% FPR thresholds from cached baseline artifacts."""
    raid = pd.read_json(RAID_PATH, lines=True)
    raid = raid[raid.generation.str.split().str.len() >= 50].reset_index(drop=True)
    raid["y"] = (raid.model != "human").astype(int)

    ppl_df = pd.read_parquet(ROOT / "data" / "ppl_features.parquet")
    bino_df = pd.read_parquet(ROOT / "data" / "binoculars_scores.parquet")
    rob_df = pd.read_parquet(ROOT / "data" / "roberta_scores.parquet")
    if len(ppl_df) != len(raid) or len(bino_df) != len(raid):
        raise ValueError(f"RAID cache mismatch: raid={len(raid)}, ppl={len(ppl_df)}, bino={len(bino_df)}")

    raid[FEATURES] = ppl_df[FEATURES]
    raid["bino_ai"] = -bino_df["score"]
    clean = raid[raid.attack == "none"]
    train, test = train_test_split(
        clean, test_size=0.3, stratify=clean.y.astype(str) + clean.domain, random_state=SEED
    )

    ppl_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[FEATURES], train.y)
    s_ppl = ppl_clf.predict_proba(test[FEATURES])[:, 1]
    s_bino = test.bino_ai.to_numpy()
    rob_test = rob_df[rob_df.set == "test"].set_index("id").loc[test.id, "score"].to_numpy()
    y_test = test.y.to_numpy()

    thresholds = {}
    specs = [
        ("ppl_lr", "baseline_ppl.json", s_ppl),
        ("binoculars", "baseline_binoculars.json", s_bino),
        ("distilroberta", "roberta.json", rob_test),
    ]
    for name, res_file, scores in specs:
        t1, tpr1, fpr1 = threshold_at_fpr(y_test, scores, max_fpr=0.01)
        _verify_baseline_parity(name, res_file, float(roc_auc_score(y_test, scores)), float(tpr1), float(fpr1))
        t5, tpr5, fpr5 = threshold_at_fpr_exact(y_test, scores, max_fpr=0.05)
        thresholds[name] = {
            "thr_1pct_fpr": float(t1),
            "raid_clean_tpr_at_1pct": float(tpr1),
            "raid_clean_fpr_at_1pct": float(fpr1),
            "thr_5pct_fpr": float(t5),
            "raid_clean_tpr_at_5pct": float(tpr5),
            "raid_clean_fpr_at_5pct": float(fpr5),
        }
    return ppl_clf, thresholds, clean


def raid_newline_stats(clean: pd.DataFrame) -> dict:
    """Measure newline-wrapping imbalance between human and AI texts in clean RAID."""
    stats = {}
    for d, g in clean.groupby("domain"):
        h = g[g.model == "human"].generation
        a = g[g.model != "human"].generation
        stats[d] = {
            "human_has_newline_rate": round(float(h.str.contains("\n", regex=False).mean()), 4) if len(h) else None,
            "human_mean_newlines": round(float(h.str.count("\n").mean()), 2) if len(h) else None,
            "ai_has_newline_rate": round(float(a.str.contains("\n", regex=False).mean()), 4) if len(a) else None,
            "ai_mean_newlines": round(float(a.str.count("\n").mean()), 2) if len(a) else None,
        }
    return stats


def _clear_mps() -> None:
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def _score_roberta_pair(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Score unwrapped and 78-col wrapped texts together from one loaded DistilRoBERTa checkpoint."""
    rob_dir = ROOT / "models" / "distilroberta"
    tok_rob = AutoTokenizer.from_pretrained(rob_dir)
    mod_rob = AutoModelForSequenceClassification.from_pretrained(rob_dir).to(DEVICE).eval()
    unwrapped = roberta_score(texts, tok_rob, mod_rob)
    wrapped = roberta_score([textwrap.fill(t, width=78) for t in texts], tok_rob, mod_rob)
    del tok_rob, mod_rob
    _clear_mps()
    return unwrapped, wrapped


def score_pre2022(df: pd.DataFrame, ppl_clf) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    if SCORES_CACHE.exists():
        cached = pd.read_parquet(SCORES_CACHE).reset_index(drop=True)
        if len(cached) == len(df) and (cached["id"].to_numpy() == df["id"].to_numpy()).all():
            if REQUIRED_SCORE_COLS.issubset(cached.columns):
                return cached
            non_roberta_cols = REQUIRED_SCORE_COLS - {"distilroberta", "distilroberta_wrapped78"}
            if non_roberta_cols.issubset(cached.columns):
                print("re-scoring DistilRoBERTa unwrapped + 78-col wrapped pair from one checkpoint...")
                unwrapped, wrapped = _score_roberta_pair(df.text.tolist())
                cached["distilroberta"] = unwrapped
                cached["distilroberta_wrapped78"] = wrapped
                cached.to_parquet(SCORES_CACHE, index=False)
                return cached

    out = df[["id", "domain", "primary_category"]].copy()
    ling = pd.DataFrame([linguistic_features(t) for t in df.text])
    out = pd.concat([out, ling], axis=1)

    print("scoring pre-2022 texts with GPT-2 perplexity baseline...")
    tok_gpt2 = AutoTokenizer.from_pretrained("gpt2")
    mod_gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
    ppl_feats = []
    for i, t in enumerate(df.text):
        ppl_feats.append(features(t, tok_gpt2, mod_gpt2))
        if (i + 1) % 200 == 0:
            print(f"  gpt2 {i + 1}/{len(df)}")
    ppl_mat = pd.DataFrame(ppl_feats, columns=FEATURES)
    for col in FEATURES:
        out[col] = ppl_mat[col]
    out["ppl_lr"] = ppl_clf.predict_proba(ppl_mat)[:, 1]
    del tok_gpt2, mod_gpt2
    _clear_mps()

    print("scoring pre-2022 texts with Binoculars (Qwen2.5-0.5B pair)...")
    tok_bino = AutoTokenizer.from_pretrained(OBSERVER)
    obs = AutoModelForCausalLM.from_pretrained(OBSERVER).to(DEVICE).eval()
    perf = AutoModelForCausalLM.from_pretrained(PERFORMER).to(DEVICE).eval()
    bino_scores = []
    for i, t in enumerate(df.text):
        bino_scores.append(-binoculars(t, tok_bino, obs, perf))
        if (i + 1) % 200 == 0:
            print(f"  binoculars {i + 1}/{len(df)}")
    out["binoculars"] = bino_scores
    del tok_bino, obs, perf
    _clear_mps()

    print("scoring pre-2022 texts with fine-tuned DistilRoBERTa (unwrapped + 78-col wrapped)...")
    unwrapped, wrapped = _score_roberta_pair(df.text.tolist())
    out["distilroberta"] = unwrapped
    out["distilroberta_wrapped78"] = wrapped

    out.to_parquet(SCORES_CACHE, index=False)
    return out


def _ablation_stats(g: pd.DataFrame, thr: float) -> dict:
    paired_diff = g["distilroberta_wrapped78"] - g["distilroberta"]
    return {
        "unwrapped_fpr": round(float((g["distilroberta"] >= thr).mean()), 4),
        "unwrapped_median": round(float(g["distilroberta"].median()), 4),
        "wrapped78_fpr": round(float((g["distilroberta_wrapped78"] >= thr).mean()), 4),
        "wrapped78_median": round(float(g["distilroberta_wrapped78"].median()), 4),
        "median_paired_logit_shift": round(float(paired_diff.median()), 4),
        "median_score_delta": round(float(g["distilroberta_wrapped78"].median() - g["distilroberta"].median()), 4),
    }


def summarize(
    df: pd.DataFrame,
    scored: pd.DataFrame,
    thresholds: dict,
    overlap_skipped: int | None,
    raid_newlines: dict,
) -> dict:
    full = scored.merge(df[["id", "title", "text"]], on="id", how="inner", validate="one_to_one")
    if len(full) != len(scored):
        raise ValueError(f"scored/df ID mismatch after merge: {len(full)} != {len(scored)}")

    ling_cols = ["word_count", "mean_sent_len", "sent_len_cv", "mattr_50", "ai_cliche_count", "mean_nll"]
    detectors = {}
    flags = {}

    for name in ["ppl_lr", "binoculars", "distilroberta"]:
        t1 = thresholds[name]["thr_1pct_fpr"]
        t5 = thresholds[name]["thr_5pct_fpr"]
        flagged = full[name] >= t1
        flags[name] = flagged

        top5 = full.nlargest(5, name)
        detectors[name] = {
            "flagged_at_1pct_thr": int(flagged.sum()),
            "fpr_at_1pct_thr": round(float(flagged.mean()), 4),
            "flagged_at_5pct_thr": int((full[name] >= t5).sum()),
            "fpr_at_5pct_thr": round(float((full[name] >= t5).mean()), 4),
            "fpr_by_domain_at_1pct_thr": {
                d: {
                    "n": int(len(g)),
                    "flagged": int((g[name] >= t1).sum()),
                    "fpr": round(float((g[name] >= t1).mean()), 4),
                }
                for d, g in full.groupby("domain")
            },
            "score_quantiles": {
                k: round(float(full[name].quantile(q)), 4)
                for k, q in [("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99), ("max", 1.0)]
            },
            "linguistic_means_flagged_vs_passed": {
                "flagged": (
                    {c: round(float(full.loc[flagged, c].mean()), 4) for c in ling_cols}
                    if flagged.any()
                    else None
                ),
                "passed": (
                    {c: round(float(full.loc[~flagged, c].mean()), 4) for c in ling_cols}
                    if (~flagged).any()
                    else None
                ),
            },
            "top_5_false_positives": [
                {
                    "id": r.id,
                    "domain": r.domain,
                    "primary_category": r.primary_category,
                    "score": round(float(getattr(r, name)), 4),
                    "flagged_at_1pct": bool(getattr(r, name) >= t1),
                    "word_count": int(r.word_count),
                    "mattr_50": float(r.mattr_50),
                    "sent_len_cv": float(r.sent_len_cv),
                    "ai_cliche_count": int(r.ai_cliche_count),
                    "preview": r.text[:180],
                }
                for r in top5.itertuples()
            ],
        }

    vote_sum = flags["ppl_lr"].astype(int) + flags["binoculars"].astype(int) + flags["distilroberta"].astype(int)
    overlap = {
        "any_1_of_3": int((vote_sum >= 1).sum()),
        "any_1_of_3_fpr": round(float((vote_sum >= 1).mean()), 4),
        "at_least_2_of_3": int((vote_sum >= 2).sum()),
        "at_least_2_of_3_fpr": round(float((vote_sum >= 2).mean()), 4),
        "all_3_of_3": int((vote_sum == 3).sum()),
        "all_3_of_3_fpr": round(float((vote_sum == 3).mean()), 4),
        "ppl_and_bino": int((flags["ppl_lr"] & flags["binoculars"]).sum()),
        "ppl_and_roberta": int((flags["ppl_lr"] & flags["distilroberta"]).sum()),
        "bino_and_roberta": int((flags["binoculars"] & flags["distilroberta"]).sum()),
    }

    rob_t1 = thresholds["distilroberta"]["thr_1pct_fpr"]
    newline_ablation = {
        "overall": _ablation_stats(full, rob_t1),
        "by_domain": {d: _ablation_stats(g, rob_t1) for d, g in full.groupby("domain")},
    }

    has_cliche = full["ai_cliche_count"] > 0
    return {
        "n_total": int(len(full)),
        "dataset_revisions": {
            "qiaojin/PubMedQA": DATASET_REVISIONS["qiaojin/PubMedQA"],
            "gfissore/arxiv-abstracts-2021": DATASET_REVISIONS["gfissore/arxiv-abstracts-2021"],
            "liamdugan/raid": DATASET_REVISIONS["liamdugan/raid"],
        },
        "counts_by_domain": {d: int(c) for d, c in full.domain.value_counts().sort_index().items()},
        "raid_overlap_in_final_corpus": 0,
        "raid_overlap_skipped_during_fetch": None if overlap_skipped is None else int(overlap_skipped),
        "thresholds_from_raid_clean_test": thresholds,
        "detectors": detectors,
        "detector_overlap_at_1pct_thr": overlap,
        "raid_newline_imbalance": raid_newlines,
        "distilroberta_newline_ablation": newline_ablation,
        "ai_cliche_prevalence_in_pre2022_human": {
            "docs_with_at_least_1_cliche": int(has_cliche.sum()),
            "rate": round(float(has_cliche.mean()), 4),
            "by_domain_rate": {
                d: round(float((g["ai_cliche_count"] > 0).mean()), 4) for d, g in full.groupby("domain")
            },
        },
    }


def main() -> None:
    df, overlap_skipped = fetch_pre2022()
    ppl_clf, thresholds, raid_clean = load_raid_models_and_thresholds()
    scored = score_pre2022(df, ppl_clf)
    res = summarize(df, scored, thresholds, overlap_skipped, raid_newline_stats(raid_clean))
    RESULTS_OUT.parent.mkdir(exist_ok=True)
    rendered = json.dumps(res, indent=2, allow_nan=False)
    RESULTS_OUT.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
