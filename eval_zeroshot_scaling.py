"""AD-44: Zero-shot observer scaling (Qwen2.5-0.5B -> 1.5B) + Fast-DetectGPT + Lastde.

Improvements over baseline_binoculars.py:
  1. Applies hygiene.clean_hygiene() to every text before scoring (no RAID newline confound).
  2. Uses GroupShuffleSplit(groups=source_id) on clean RAID into strictly disjoint 50/50
     calibration and locked test splits (0 shared source_ids), and drops cal source_ids
     from paraphrase evaluation.
  3. Fits 1% and 5% FPR thresholds strictly on the calibration split (no test-set threshold
     leakage) and evaluates locked clean test, leak-free paraphrase, and 600 pre-2022 human
     academic papers (with exact one-sided 95% Clopper-Pearson upper bounds on OOD FPR).
  4. Extracts Binoculars, Fast-DetectGPT (pair/base/instruct), and Lastde Diversity Entropy
     from the same fp16 MPS forward passes.

Caches: data/zeroshot_<scale>_scores.parquet
Output: results/zeroshot_scaling.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline_ppl import DEVICE, ROOT, SEED
from eval_pre2022_human import DATA_OUT as PRE2022_PATH
from eval_pre2022_human import RAID_PATH, _clear_mps, threshold_at_fpr_exact
import hygiene
import zeroshot as zs

RESULTS_OUT = ROOT / "results" / "zeroshot_scaling.json"
MODEL_PAIRS: dict[str, tuple[str, str]] = {
    "0.5b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    "1.5b": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "3b": ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
}


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for binomial k/n."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial counts: k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if k == n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def group_split_raid(
    df: pd.DataFrame, *, seed: int = SEED, test_size: float = 0.5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Split clean RAID by source_id into disjoint cal and test, and drop cal source_ids from paraphrase."""
    clean = df[df.attack == "none"].reset_index(drop=True)
    para = df[df.attack == "paraphrase"].reset_index(drop=True)

    # GroupShuffleSplit is intentionally unstratified; keeps AD-44 locked seed-13 splits exact.
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    cal_idx, test_idx = next(splitter.split(clean, groups=clean.source_id))
    cal = clean.iloc[cal_idx].reset_index(drop=True)
    test = clean.iloc[test_idx].reset_index(drop=True)

    cal_sources = set(cal.source_id)
    if cal_sources & set(test.source_id):
        raise ValueError("source_id leakage detected between cal and test splits")

    leaked_para = para.source_id.isin(cal_sources)
    para_clean = para[~leaked_para].reset_index(drop=True)
    return cal, test, para_clean, int(leaked_para.sum())


def load_corpora() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load RAID (>= 50 words) and 600 pre-2022 human papers with Step 0 hygiene applied."""
    raid = pd.read_json(RAID_PATH, lines=True)
    raid = raid[raid.generation.str.split().str.len() >= 50].reset_index(drop=True)
    raid["y"] = (raid.model != "human").astype(int)
    raid["clean_text"] = [hygiene.clean_hygiene(t).cleaned_text for t in raid.generation]

    pre2022 = pd.read_json(PRE2022_PATH, lines=True).reset_index(drop=True)
    pre2022["clean_text"] = [hygiene.clean_hygiene(t).cleaned_text for t in pre2022.text]
    return raid, pre2022


def default_batch_size_for_scale(scale: str, device: str = DEVICE) -> int:
    """Choose an MPS-safe default batch size for 16 GB unified memory."""
    if str(device).startswith("mps") and scale != "0.5b":
        return 1
    return 4


def _dtype_name_for_device(device: str = DEVICE) -> str:
    return "float16" if str(device).startswith("mps") else "float32"


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_text_atomic(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def compute_corpus_sha256(doc_ids: list[str], texts: list[str]) -> str:
    """Hash ordered (doc_id, text) pairs with length prefixes to catch text/hygiene drift."""
    h = hashlib.sha256()
    for doc_id, text in zip(doc_ids, texts):
        id_b = str(doc_id).encode("utf-8")
        txt_b = str(text).encode("utf-8")
        h.update(f"{len(id_b)}:".encode("ascii"))
        h.update(id_b)
        h.update(f":{len(txt_b)}:".encode("ascii"))
        h.update(txt_b)
        h.update(b"\n")
    return h.hexdigest()


def _meta_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def _build_provenance(
    scale: str, dtype_name: str, max_length: int, corpus_sha256: str, doc_count: int
) -> dict:
    return {
        "models": list(MODEL_PAIRS[scale]),
        "dtype": dtype_name,
        "max_length": max_length,
        "corpus_sha256": corpus_sha256,
        "doc_count": doc_count,
    }


def _read_meta(path: Path) -> dict | None:
    meta_file = _meta_path(path)
    if not meta_file.exists():
        return None
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _provenance_matches(
    meta: dict | None,
    *,
    scale: str,
    max_length: int,
    corpus_sha256: str,
    doc_count: int,
    expected_dtype: str | None = None,
) -> bool:
    if meta is None:
        return False
    dtype_val = meta.get("dtype")
    if not isinstance(dtype_val, str) or not dtype_val:
        return False
    if expected_dtype is not None and dtype_val != expected_dtype:
        return False
    return (
        meta.get("models") == list(MODEL_PAIRS[scale])
        and meta.get("max_length") == max_length
        and meta.get("corpus_sha256") == corpus_sha256
        and meta.get("doc_count") == doc_count
    )


def _all_scores_finite(df: pd.DataFrame) -> bool:
    return bool(np.isfinite(df[list(zs.SCORE_COLS)].to_numpy(dtype=np.float64)).all())


def score_or_load_scale(
    scale: str,
    doc_ids: list[str],
    texts: list[str],
    *,
    data_dir: Path | None = None,
    cache_prefix: str = "zeroshot",
    batch_size: int | None = None,
    max_length: int = 512,
    checkpoint_every: int = 200,
) -> tuple[pd.DataFrame, float | None, str]:
    """Score all documents with one observer/performer pair, with provenance-checked cache and resume."""
    if scale not in MODEL_PAIRS:
        raise ValueError(f"unknown scale: {scale!r} (expected one of {sorted(MODEL_PAIRS)})")
    if checkpoint_every < 1:
        raise ValueError(f"checkpoint_every must be >= 1, got {checkpoint_every}")
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}")
    effective_bs = default_batch_size_for_scale(scale, DEVICE) if batch_size is None else batch_size
    if effective_bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {effective_bs}")
    if len(doc_ids) != len(texts):
        raise ValueError(f"doc_ids length ({len(doc_ids)}) != texts length ({len(texts)})")
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("doc_ids must be unique")

    required = ["id", *zs.SCORE_COLS]
    required_set = set(required)
    expected_dtype = _dtype_name_for_device(DEVICE)
    if not doc_ids:
        return pd.DataFrame(columns=required), 0.0, expected_dtype

    out_dir = (ROOT / "data") if data_dir is None else data_dir
    corpus_sha = compute_corpus_sha256(doc_ids, texts)
    cache_path = out_dir / f"{cache_prefix}_{scale}_scores.parquet"
    ckpt_path = out_dir / f"{cache_prefix}_{scale}_scores.partial.parquet"

    if cache_path.exists():
        cache_meta = _read_meta(cache_path)
        if _provenance_matches(
            cache_meta,
            scale=scale,
            max_length=max_length,
            corpus_sha256=corpus_sha,
            doc_count=len(doc_ids),
        ):
            cached = pd.read_parquet(cache_path).reset_index(drop=True)
            if (
                required_set.issubset(cached.columns)
                and cached["id"].tolist() == doc_ids
                and _all_scores_finite(cached)
            ):
                cached_dtype = str(cache_meta["dtype"])
                print(f"[{scale}] loaded verified cache {cache_path} ({len(cached)} rows, dtype={cached_dtype})")
                return cached[required], None, cached_dtype
        print(f"[{scale}] ignoring stale or unverified cache {cache_path}; re-scoring")

    valid_ids = set(doc_ids)
    partial_frames: list[pd.DataFrame] = []
    scored_ids: set[str] = set()
    if ckpt_path.exists():
        ckpt_meta = _read_meta(ckpt_path)
        if _provenance_matches(
            ckpt_meta,
            scale=scale,
            max_length=max_length,
            corpus_sha256=corpus_sha,
            doc_count=len(doc_ids),
            expected_dtype=expected_dtype,
        ):
            ckpt = pd.read_parquet(ckpt_path).reset_index(drop=True)
            if required_set.issubset(ckpt.columns):
                ckpt = ckpt[required]
                finite_mask = np.isfinite(ckpt[list(zs.SCORE_COLS)].to_numpy(dtype=np.float64)).all(axis=1)
                ckpt = ckpt[finite_mask & ckpt["id"].isin(valid_ids)].drop_duplicates(subset=["id"], keep="last")
                if len(ckpt) > 0:
                    partial_frames.append(ckpt.reset_index(drop=True))
                    scored_ids = set(ckpt["id"].tolist())
                    print(f"[{scale}] resuming from partial checkpoint ({len(scored_ids)}/{len(doc_ids)} already scored)")
        else:
            print(f"[{scale}] ignoring mismatched partial checkpoint {ckpt_path}")

    provenance = _build_provenance(scale, expected_dtype, max_length, corpus_sha, len(doc_ids))
    provenance_json = json.dumps(provenance, indent=2) + "\n"
    resumed = len(scored_ids) > 0
    missing = [(doc_id, text) for doc_id, text in zip(doc_ids, texts) if doc_id not in scored_ids]
    elapsed: float | None = None

    if missing:
        # Sort missing docs ascending by character length so each checkpoint chunk has tight padding.
        missing.sort(key=lambda pair: len(pair[1]))
        obs_id, perf_id = MODEL_PAIRS[scale]
        dtype = torch.float16 if expected_dtype == "float16" else torch.float32
        print(f"[{scale}] loading {obs_id} + {perf_id} on {DEVICE} ({dtype}, bs={effective_bs})...")
        t0 = time.perf_counter()
        tok = obs = perf = None
        done_total = len(scored_ids)
        try:
            tok = AutoTokenizer.from_pretrained(obs_id)
            obs = AutoModelForCausalLM.from_pretrained(obs_id, dtype=dtype).to(DEVICE).eval()
            perf = AutoModelForCausalLM.from_pretrained(perf_id, dtype=dtype).to(DEVICE).eval()
            for start in range(0, len(missing), checkpoint_every):
                chunk = missing[start : start + checkpoint_every]
                chunk_ids = [doc_id for doc_id, _ in chunk]
                chunk_texts = [text for _, text in chunk]
                chunk_df = zs.score_texts_with_pair(
                    chunk_texts,
                    tok,
                    obs,
                    perf,
                    device=DEVICE,
                    batch_size=effective_bs,
                    max_length=max_length,
                    progress_every=0,
                )
                chunk_df.insert(0, "id", chunk_ids)
                partial_frames.append(chunk_df)
                done_total += len(chunk_ids)
                combined = pd.concat(partial_frames, ignore_index=True)
                _write_parquet_atomic(combined, ckpt_path)
                _write_text_atomic(provenance_json, _meta_path(ckpt_path))
                _clear_mps()
                print(
                    f"  [{scale}] checkpointed {done_total}/{len(doc_ids)} "
                    f"({round(time.perf_counter() - t0, 1)}s)",
                    flush=True,
                )
        finally:
            del tok, obs, perf
            _clear_mps()
        elapsed = None if resumed else round(time.perf_counter() - t0, 1)

    final_df = (
        pd.concat(partial_frames, ignore_index=True)
        .drop_duplicates(subset=["id"], keep="last")
        .set_index("id")
        .loc[doc_ids]
        .reset_index()
    )[required]
    if not _all_scores_finite(final_df):
        raise ValueError(f"[{scale}] non-finite scores detected in final dataframe")

    _write_parquet_atomic(final_df, cache_path)
    _write_text_atomic(provenance_json, _meta_path(cache_path))
    ckpt_path.unlink(missing_ok=True)
    _meta_path(ckpt_path).unlink(missing_ok=True)
    print(f"[{scale}] finalized {len(final_df)} docs -> {cache_path}")
    return final_df, elapsed, expected_dtype


def evaluate_scale(
    scale: str,
    scores_df: pd.DataFrame,
    cal: pd.DataFrame,
    test: pd.DataFrame,
    para: pd.DataFrame,
    pre2022: pd.DataFrame,
    elapsed_s: float | None,
    *,
    dtype: str | None = None,
) -> dict:
    """Evaluate all zero-shot statistics using thresholds frozen strictly on `cal`."""
    if not scores_df["id"].is_unique:
        raise ValueError(f"[{scale}] duplicate IDs in scores_df")
    if not _all_scores_finite(scores_df):
        raise ValueError(f"[{scale}] non-finite scores passed to evaluate_scale")
    idx_scores = scores_df.set_index("id")
    cal_s = idx_scores.loc[cal.id]
    test_s = idx_scores.loc[test.id]
    para_s = idx_scores.loc[para.id]
    pre_s = idx_scores.loc[pre2022.id]

    y_cal = cal.y.to_numpy()
    y_test = test.y.to_numpy()
    y_para = para.y.to_numpy()
    h_test_mask = y_test == 0
    h_test_n = int(h_test_mask.sum())

    stats_out = {}
    for stat in zs.PRIMARY_STATS:
        sc_cal = cal_s[stat].to_numpy()
        sc_test = test_s[stat].to_numpy()
        sc_para = para_s[stat].to_numpy()
        sc_pre = pre_s[stat].to_numpy()

        thr1, cal_tpr1, cal_fpr1 = threshold_at_fpr_exact(y_cal, sc_cal, max_fpr=0.01)
        thr5, cal_tpr5, cal_fpr5 = threshold_at_fpr_exact(y_cal, sc_cal, max_fpr=0.05)

        test_h_flagged = int((sc_test[h_test_mask] >= thr1).sum())
        pre_flagged1 = int((sc_pre >= thr1).sum())
        pre_flagged5 = int((sc_pre >= thr5).sum())

        by_domain_test = {}
        for dom in sorted(test.domain.unique()):
            m = test.domain.to_numpy() == dom
            by_domain_test[dom] = round(float(roc_auc_score(y_test[m], sc_test[m])), 4)

        by_model_test = {}
        h_scores = sc_test[h_test_mask]
        for model_name in sorted(test.loc[test.y == 1, "model"].unique()):
            m = test.model.to_numpy() == model_name
            ai_scores = sc_test[m]
            by_model_test[model_name] = round(
                float(roc_auc_score(np.r_[np.zeros(h_test_n), np.ones(len(ai_scores))], np.r_[h_scores, ai_scores])),
                4,
            )

        pre_by_domain = {}
        for dom in sorted(pre2022.domain.unique()):
            m = pre2022.domain.to_numpy() == dom
            k = int((sc_pre[m] >= thr1).sum())
            n = int(m.sum())
            pre_by_domain[dom] = {
                "n": n,
                "flagged": k,
                "fpr": round(k / n, 4),
                "cp_95_upper": round(clopper_pearson_upper(k, n), 4),
            }

        stats_out[stat] = {
            "cal_thresholds": {
                "thr_1pct_fpr": round(thr1, 5),
                "cal_tpr_at_1pct": round(cal_tpr1, 4),
                "cal_fpr_at_1pct": round(cal_fpr1, 4),
                "thr_5pct_fpr": round(thr5, 5),
                "cal_tpr_at_5pct": round(cal_tpr5, 4),
                "cal_fpr_at_5pct": round(cal_fpr5, 4),
            },
            "clean_test": {
                "auroc": round(float(roc_auc_score(y_test, sc_test)), 4),
                "tpr_at_cal_1pct_thr": round(float((sc_test[y_test == 1] >= thr1).mean()), 4),
                "fpr_at_cal_1pct_thr": round(test_h_flagged / h_test_n, 4),
                "fpr_cp_95_upper": round(clopper_pearson_upper(test_h_flagged, h_test_n), 4),
                "tpr_at_cal_5pct_thr": round(float((sc_test[y_test == 1] >= thr5).mean()), 4),
                "fpr_at_cal_5pct_thr": round(float((sc_test[h_test_mask] >= thr5).mean()), 4),
                "auroc_by_domain": by_domain_test,
                "auroc_by_model": by_model_test,
            },
            "paraphrase_test": {
                "auroc": round(float(roc_auc_score(y_para, sc_para)), 4),
                "ai_recall_at_cal_1pct_thr": round(float((sc_para[y_para == 1] >= thr1).mean()), 4),
                "human_flagged_at_cal_1pct_thr": round(float((sc_para[y_para == 0] >= thr1).mean()), 4),
            },
            "pre2022_human_ood": {
                "n": int(len(pre2022)),
                "flagged_at_cal_1pct_thr": pre_flagged1,
                "fpr_at_cal_1pct_thr": round(pre_flagged1 / len(pre2022), 4),
                "fpr_cp_95_upper": round(clopper_pearson_upper(pre_flagged1, len(pre2022)), 4),
                "flagged_at_cal_5pct_thr": pre_flagged5,
                "fpr_at_cal_5pct_thr": round(pre_flagged5 / len(pre2022), 4),
                "by_domain_at_cal_1pct_thr": pre_by_domain,
            },
        }

    return {
        "models": list(MODEL_PAIRS[scale]),
        "dtype": _dtype_name_for_device(DEVICE) if dtype is None else dtype,
        "elapsed_seconds": elapsed_s,
        "statistics": stats_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AD-44 zero-shot scaling evaluation")
    parser.add_argument("--scales", nargs="+", default=["0.5b", "1.5b"], choices=list(MODEL_PAIRS))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    args = parser.parse_args()

    raid, pre2022 = load_corpora()
    cal, test, para, para_dropped = group_split_raid(raid, seed=SEED, test_size=0.5)

    # Combine unique evaluation IDs across RAID + pre-2022 human papers.
    raid_sub = pd.concat([cal, test, para], ignore_index=True).drop_duplicates(subset=["id"])
    all_ids = raid_sub["id"].tolist() + pre2022["id"].tolist()
    all_texts = raid_sub["clean_text"].tolist() + pre2022["clean_text"].tolist()
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate IDs across RAID and pre-2022 corpora")

    scales_out = {}
    for scale in args.scales:
        scores_df, elapsed_s, dtype_name = score_or_load_scale(
            scale,
            all_ids,
            all_texts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            checkpoint_every=args.checkpoint_every,
        )
        scales_out[scale] = evaluate_scale(
            scale, scores_df, cal, test, para, pre2022, elapsed_s, dtype=dtype_name
        )

    summary_table = {}
    for scale, block in scales_out.items():
        summary_table[scale] = {
            stat: {
                "clean_auroc": m["clean_test"]["auroc"],
                "gpt4_auroc": m["clean_test"]["auroc_by_model"].get("gpt4"),
                "clean_tpr_at_cal_1pct": m["clean_test"]["tpr_at_cal_1pct_thr"],
                "clean_test_fpr_at_cal_1pct": m["clean_test"]["fpr_at_cal_1pct_thr"],
                "paraphrase_auroc": m["paraphrase_test"]["auroc"],
                "paraphrase_ai_recall": m["paraphrase_test"]["ai_recall_at_cal_1pct_thr"],
                "pre2022_ood_fpr": m["pre2022_human_ood"]["fpr_at_cal_1pct_thr"],
                "pre2022_ood_cp95_upper": m["pre2022_human_ood"]["fpr_cp_95_upper"],
            }
            for stat, m in block["statistics"].items()
        }

    res = {
        "seed": SEED,
        "hygiene_applied": True,
        "split_method": "GroupShuffleSplit(groups=source_id, test_size=0.5)",
        "splits": {
            "cal_n": int(len(cal)),
            "cal_human_n": int((cal.y == 0).sum()),
            "test_n": int(len(test)),
            "test_human_n": int((test.y == 0).sum()),
            "paraphrase_n": int(len(para)),
            "paraphrase_dropped_cal_overlap": para_dropped,
            "pre2022_human_n": int(len(pre2022)),
            "cal_test_source_overlap": 0,
        },
        "summary_comparison": summary_table,
        "scales": scales_out,
    }
    rendered = json.dumps(res, indent=2, allow_nan=False)
    _write_text_atomic(rendered + "\n", RESULTS_OUT)
    print(json.dumps(summary_table, indent=2))


if __name__ == "__main__":
    main()
