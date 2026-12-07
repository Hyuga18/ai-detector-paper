"""Pre-AD-16 statistical validity audit (Tasks 3-5): cached scores only, zero new inference.

Computes:
  1. Task 3 (Option 3A) & Task 4 -> results/validity_bootstrap_ci.json:
     - Paired source_id-grouped bootstrap 95% CIs (2,000 resamples, seed=13) for every
       AUROC and frozen-threshold TPR / paraphrase rate reported in README.md (§1 baselines
       and §4 AD-44 zero-shot scaling across 0.5b and 1.5b).
     - Per-domain paraphrase AUROC, AI recall, and human-flagged rate + CIs on cached
       AD-44 scores (abstracts, books, news), plus audit of the raid_expanded paraphrase_test
       domain confound (abstracts + reviews human only vs 6 AI domains; only 17/479 cached).
     - Paired bootstrap 95% CIs on differences for every README comparison: 1.5b vs 0.5b per
       statistic, Binoculars vs fast_detect_pair, lastde_inst vs Binoculars, and §1 baselines.
  2. Task 5 -> results/formatting_probe.json:
     - Formatting-only logistic regression trained on raid_expanded train and scored on test,
       comparing raw text (joined by raw_id from data/v1_sources/) vs hygiene.clean_hygiene(),
       overall and per domain (with paired source_id-grouped bootstrap 95% CIs and top weights)
       on both full train/test and clean-only (attack == "none") splits.
"""
import argparse
import json
import re
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline_ppl import FEATURES as PPL_FEATURES, ROOT, SEED
from eval_pre2022_human import load_raid_models_and_thresholds
from eval_zeroshot_scaling import (
    _write_text_atomic,
    group_split_raid,
    load_corpora,
    threshold_at_fpr_exact,
)
import hygiene
import zeroshot as zs

CI_RESULTS_OUT = ROOT / "results" / "validity_bootstrap_ci.json"
FORMAT_PROBE_OUT = ROOT / "results" / "formatting_probe.json"

DEFAULT_N_BOOT = 2000
FORMATTING_FEATURES: tuple[str, ...] = (
    "newline_count",
    "newline_density",
    "double_newline_count",
    "curly_quote_density",
    "straight_quote_density",
    "curly_quote_share",
    "double_space_count",
    "trailing_whitespace_lines",
    "space_before_punct_count",
    "non_ascii_ratio",
)

LINEBREAK_RE = re.compile(r"\r\n|\r|\n")
DOUBLE_NEWLINE_RE = re.compile(r"(?:\r\n|\r|\n)[ \t]*(?:\r\n|\r|\n)+")
DOUBLE_SPACE_RE = re.compile(r"  +")
SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+[,.!?;:]")
CURLY_QUOTES = frozenset("\u2018\u2019\u201c\u201d")
STRAIGHT_QUOTES = frozenset("'\"")


# ---------------------------------------------------------------------------
# Fast exact AUROC and paired source_id-grouped bootstrap
# ---------------------------------------------------------------------------


def fast_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC matching sklearn.metrics.roc_auc_score including ties."""
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    if y_arr.ndim != 1 or s_arr.ndim != 1 or len(y_arr) != len(s_arr) or len(y_arr) == 0:
        raise ValueError("y and scores must be non-empty 1D arrays of equal length")
    if not np.isfinite(s_arr).all():
        raise ValueError("scores contain NaN or Inf")
    pos = y_arr == 1
    n1 = int(pos.sum())
    n0 = len(y_arr) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("AUROC requires both class 0 and class 1")
    ranks = rankdata(s_arr, method="average")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _group_members(groups: np.ndarray) -> list[np.ndarray]:
    """Map each unique group (in sorted deterministic order) to its integer row indices."""
    g_str = np.asarray(groups, dtype=str)
    buckets: dict[str, list[int]] = {}
    for idx, g in enumerate(g_str.tolist()):
        buckets.setdefault(g, []).append(idx)
    return [np.asarray(buckets[k], dtype=np.int64) for k in sorted(buckets)]


def paired_group_bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = SEED,
    alpha: float = 0.05,
    require_both_classes: bool = True,
) -> dict:
    """Percentile (1 - alpha) CI via cluster bootstrap resampled by `groups` (source_id)."""
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    members = _group_members(groups)
    n_groups = len(members)
    if n_groups < 2:
        raise ValueError(f"bootstrap requires >= 2 groups, got {n_groups}")

    est = float(metric_fn(y_arr, s_arr))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))

    vals: list[float] = []
    for row_draw in draws:
        idx = np.concatenate([members[g] for g in row_draw])
        yb = y_arr[idx]
        if require_both_classes and (yb.min() == yb.max()):
            continue
        vals.append(float(metric_fn(yb, s_arr[idx])))

    if len(vals) < max(50, int(0.8 * n_boot)):
        raise ValueError(f"too few valid bootstrap draws: {len(vals)}/{n_boot}")
    lo, hi = np.quantile(vals, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": round(est, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_boot": int(n_boot),
        "n_valid": int(len(vals)),
        "n_groups": int(n_groups),
    }


def paired_group_bootstrap_diff_ci(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = SEED,
    alpha: float = 0.05,
    require_both_classes: bool = True,
) -> dict:
    """Paired cluster-bootstrap CI for metric(scores_b) - metric(scores_a) on identical draws."""
    y_arr = np.asarray(y, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    if len(sa) != len(sb) or len(sa) != len(y_arr):
        raise ValueError("y, scores_a, and scores_b must have identical length")
    members = _group_members(groups)
    n_groups = len(members)
    if n_groups < 2:
        raise ValueError(f"paired bootstrap requires >= 2 groups, got {n_groups}")

    diff_est = float(metric_fn(y_arr, sb) - metric_fn(y_arr, sa))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))

    diffs: list[float] = []
    for row_draw in draws:
        idx = np.concatenate([members[g] for g in row_draw])
        yb = y_arr[idx]
        if require_both_classes and (yb.min() == yb.max()):
            continue
        diffs.append(float(metric_fn(yb, sb[idx]) - metric_fn(yb, sa[idx])))

    if len(diffs) < max(50, int(0.8 * n_boot)):
        raise ValueError(f"too few valid paired bootstrap draws: {len(diffs)}/{n_boot}")
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    lo_f, hi_f = float(lo), float(hi)
    return {
        "diff": round(diff_est, 4),
        "ci_low": round(lo_f, 4),
        "ci_high": round(hi_f, 4),
        "excludes_zero": bool(lo_f > 0.0 or hi_f < 0.0),
        "n_boot": int(n_boot),
        "n_valid": int(len(diffs)),
        "n_groups": int(n_groups),
    }


def _paired_diff_rate_at_thrs(
    y: np.ndarray,
    scores_a: np.ndarray,
    thr_a: float,
    scores_b: np.ndarray,
    thr_b: float,
    groups: np.ndarray,
    *,
    target_class: int,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired bootstrap CI for indicator_rate(b >= thr_b) - indicator_rate(a >= thr_a)."""
    mask = y == target_class
    ind_a = (scores_a[mask] >= thr_a).astype(np.float64)
    ind_b = (scores_b[mask] >= thr_b).astype(np.float64)
    sub_y = y[mask]
    sub_g = np.asarray(groups)[mask]
    return paired_group_bootstrap_diff_ci(
        sub_y,
        ind_a,
        ind_b,
        sub_g,
        lambda _yb, sb: float(sb.mean()),
        n_boot=n_boot,
        seed=seed,
        require_both_classes=False,
    )


def _rate_ci_on_class(
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    thr: float,
    *,
    target_class: int,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = SEED,
) -> dict:
    mask = y == target_class
    ind = (scores[mask] >= thr).astype(np.float64)
    return paired_group_bootstrap_ci(
        y[mask],
        ind,
        np.asarray(groups)[mask],
        lambda _yb, sb: float(sb.mean()),
        n_boot=n_boot,
        seed=seed,
        require_both_classes=False,
    )


# ---------------------------------------------------------------------------
# Tasks 3 & 4: Bootstrap CIs on cached AD-44 and §1 baseline scores
# ---------------------------------------------------------------------------


def compute_ad44_bootstrap_cis(*, n_boot: int = DEFAULT_N_BOOT, seed: int = SEED) -> dict:
    """Compute source_id-grouped 95% CIs and pairwise differences on cached AD-44 scores."""
    raid, _ = load_corpora()
    cal, test, para, para_dropped = group_split_raid(raid, seed=SEED, test_size=0.5)

    saved_scaling = json.loads((ROOT / "results" / "zeroshot_scaling.json").read_text(encoding="utf-8"))
    scales_scores: dict[str, pd.DataFrame] = {}
    for scale in ("0.5b", "1.5b"):
        p = ROOT / "data" / f"zeroshot_{scale}_scores.parquet"
        scales_scores[scale] = pd.read_parquet(p).set_index("id")

    y_cal = cal.y.to_numpy(dtype=np.int64)
    y_test = test.y.to_numpy(dtype=np.int64)
    g_test = test.source_id.astype(str).to_numpy()
    y_para = para.y.to_numpy(dtype=np.int64)
    g_para = para.source_id.astype(str).to_numpy()

    thresholds: dict[str, dict[str, float]] = {}
    scales_out: dict[str, dict] = {}
    test_arrays: dict[tuple[str, str], np.ndarray] = {}
    para_arrays: dict[tuple[str, str], np.ndarray] = {}

    for scale in ("0.5b", "1.5b"):
        idx_df = scales_scores[scale]
        cal_s = idx_df.loc[cal.id]
        test_s = idx_df.loc[test.id]
        para_s = idx_df.loc[para.id]
        thresholds[scale] = {}
        scales_out[scale] = {}

        for stat in zs.PRIMARY_STATS:
            sc_cal = cal_s[stat].to_numpy(dtype=np.float64)
            sc_test = test_s[stat].to_numpy(dtype=np.float64)
            sc_para = para_s[stat].to_numpy(dtype=np.float64)
            test_arrays[(scale, stat)] = sc_test
            para_arrays[(scale, stat)] = sc_para

            thr1, _, _ = threshold_at_fpr_exact(y_cal, sc_cal, max_fpr=0.01)
            thresholds[scale][stat] = thr1

            # Assert exact parity against frozen results/zeroshot_scaling.json.
            ref_block = saved_scaling["scales"][scale]["statistics"][stat]
            if abs(fast_auroc(y_test, sc_test) - ref_block["clean_test"]["auroc"]) >= 1e-4:
                raise ValueError(f"clean AUROC parity drift on {scale}/{stat}")
            if abs(thr1 - ref_block["cal_thresholds"]["thr_1pct_fpr"]) >= 1e-4:
                raise ValueError(f"frozen threshold parity drift on {scale}/{stat}")

            by_model_ci = {}
            for model_name in sorted(test.loc[test.y == 1, "model"].unique()):
                m = (test.y.to_numpy() == 0) | (test.model.to_numpy() == model_name)
                by_model_ci[model_name] = paired_group_bootstrap_ci(
                    y_test[m], sc_test[m], g_test[m], fast_auroc, n_boot=n_boot, seed=seed
                )

            para_by_dom = {}
            for dom in sorted(para.domain.unique()):
                dm = para.domain.to_numpy() == dom
                para_by_dom[dom] = {
                    "n_human": int((y_para[dm] == 0).sum()),
                    "n_ai": int((y_para[dm] == 1).sum()),
                    "auroc": paired_group_bootstrap_ci(
                        y_para[dm], sc_para[dm], g_para[dm], fast_auroc, n_boot=n_boot, seed=seed
                    ),
                    "ai_recall_at_cal_1pct": _rate_ci_on_class(
                        y_para[dm], sc_para[dm], g_para[dm], thr1, target_class=1, n_boot=n_boot, seed=seed
                    ),
                    "human_flagged_at_cal_1pct": _rate_ci_on_class(
                        y_para[dm], sc_para[dm], g_para[dm], thr1, target_class=0, n_boot=n_boot, seed=seed
                    ),
                }

            scales_out[scale][stat] = {
                "frozen_thr_1pct_fpr": round(thr1, 5),
                "clean_test": {
                    "auroc": paired_group_bootstrap_ci(y_test, sc_test, g_test, fast_auroc, n_boot=n_boot, seed=seed),
                    "tpr_at_cal_1pct": _rate_ci_on_class(
                        y_test, sc_test, g_test, thr1, target_class=1, n_boot=n_boot, seed=seed
                    ),
                    "auroc_by_model": by_model_ci,
                },
                "paraphrase_test": {
                    "auroc": paired_group_bootstrap_ci(y_para, sc_para, g_para, fast_auroc, n_boot=n_boot, seed=seed),
                    "ai_recall_at_cal_1pct": _rate_ci_on_class(
                        y_para, sc_para, g_para, thr1, target_class=1, n_boot=n_boot, seed=seed
                    ),
                    "human_flagged_at_cal_1pct": _rate_ci_on_class(
                        y_para, sc_para, g_para, thr1, target_class=0, n_boot=n_boot, seed=seed
                    ),
                    "by_domain": para_by_dom,
                },
            }

    # Pairwise comparisons: 1.5b - 0.5b per statistic.
    scale_diffs: dict[str, dict] = {}
    gpt4_mask = (test.y.to_numpy() == 0) | (test.model.to_numpy() == "gpt4")
    for stat in zs.PRIMARY_STATS:
        t05, t15 = test_arrays[("0.5b", stat)], test_arrays[("1.5b", stat)]
        p05, p15 = para_arrays[("0.5b", stat)], para_arrays[("1.5b", stat)]
        thr05, thr15 = thresholds["0.5b"][stat], thresholds["1.5b"][stat]

        para_dom_diffs = {}
        for dom in sorted(para.domain.unique()):
            dm = para.domain.to_numpy() == dom
            para_dom_diffs[dom] = {
                "auroc": paired_group_bootstrap_diff_ci(
                    y_para[dm], p05[dm], p15[dm], g_para[dm], fast_auroc, n_boot=n_boot, seed=seed
                ),
                "ai_recall_at_cal_1pct": _paired_diff_rate_at_thrs(
                    y_para[dm], p05[dm], thr05, p15[dm], thr15, g_para[dm], target_class=1, n_boot=n_boot, seed=seed
                ),
            }

        model_diffs = {}
        for model_name in sorted(test.loc[test.y == 1, "model"].unique()):
            mm = (test.y.to_numpy() == 0) | (test.model.to_numpy() == model_name)
            model_diffs[model_name] = paired_group_bootstrap_diff_ci(
                y_test[mm], t05[mm], t15[mm], g_test[mm], fast_auroc, n_boot=n_boot, seed=seed
            )

        scale_diffs[stat] = {
            "clean_auroc": paired_group_bootstrap_diff_ci(y_test, t05, t15, g_test, fast_auroc, n_boot=n_boot, seed=seed),
            "clean_tpr_at_cal_1pct": _paired_diff_rate_at_thrs(
                y_test, t05, thr05, t15, thr15, g_test, target_class=1, n_boot=n_boot, seed=seed
            ),
            "gpt4_auroc": paired_group_bootstrap_diff_ci(
                y_test[gpt4_mask], t05[gpt4_mask], t15[gpt4_mask], g_test[gpt4_mask], fast_auroc, n_boot=n_boot, seed=seed
            ),
            "clean_auroc_by_model": model_diffs,
            "paraphrase_auroc": paired_group_bootstrap_diff_ci(
                y_para, p05, p15, g_para, fast_auroc, n_boot=n_boot, seed=seed
            ),
            "paraphrase_ai_recall": _paired_diff_rate_at_thrs(
                y_para, p05, thr05, p15, thr15, g_para, target_class=1, n_boot=n_boot, seed=seed
            ),
            "paraphrase_human_flagged": _paired_diff_rate_at_thrs(
                y_para, p05, thr05, p15, thr15, g_para, target_class=0, n_boot=n_boot, seed=seed
            ),
            "paraphrase_by_domain": para_dom_diffs,
        }

    # Pairwise comparisons: Binoculars vs fast_detect_pair and lastde_inst vs Binoculars.
    stat_pairs: dict[str, dict] = {}
    for scale in ("0.5b", "1.5b"):
        stat_pairs[scale] = {}
        for name_b, name_a in (("binoculars", "fast_detect_pair"), ("lastde_inst", "binoculars")):
            key = f"{name_b}_minus_{name_a}"
            ta, tb = test_arrays[(scale, name_a)], test_arrays[(scale, name_b)]
            pa, pb = para_arrays[(scale, name_a)], para_arrays[(scale, name_b)]
            thra, thrb = thresholds[scale][name_a], thresholds[scale][name_b]
            stat_pairs[scale][key] = {
                "clean_auroc": paired_group_bootstrap_diff_ci(y_test, ta, tb, g_test, fast_auroc, n_boot=n_boot, seed=seed),
                "clean_tpr_at_cal_1pct": _paired_diff_rate_at_thrs(
                    y_test, ta, thra, tb, thrb, g_test, target_class=1, n_boot=n_boot, seed=seed
                ),
                "gpt4_auroc": paired_group_bootstrap_diff_ci(
                    y_test[gpt4_mask], ta[gpt4_mask], tb[gpt4_mask], g_test[gpt4_mask], fast_auroc, n_boot=n_boot, seed=seed
                ),
                "paraphrase_auroc": paired_group_bootstrap_diff_ci(
                    y_para, pa, pb, g_para, fast_auroc, n_boot=n_boot, seed=seed
                ),
                "paraphrase_ai_recall": _paired_diff_rate_at_thrs(
                    y_para, pa, thra, pb, thrb, g_para, target_class=1, n_boot=n_boot, seed=seed
                ),
            }

    return {
        "splits": {
            "cal_n": int(len(cal)),
            "test_n": int(len(test)),
            "test_groups": int(test.source_id.nunique()),
            "paraphrase_n": int(len(para)),
            "paraphrase_groups": int(para.source_id.nunique()),
            "paraphrase_dropped_cal_overlap": int(para_dropped),
            "paraphrase_counts_by_domain": {
                dom: {
                    "human": int((para.loc[para.domain == dom, "y"] == 0).sum()),
                    "ai": int((para.loc[para.domain == dom, "y"] == 1).sum()),
                }
                for dom in sorted(para.domain.unique())
            },
        },
        "scales": scales_out,
        "pairwise_diffs": {
            "scale_1.5b_minus_0.5b": scale_diffs,
            "within_scale_stat_pairs": stat_pairs,
        },
    }


def compute_legacy_baseline_bootstrap_cis(*, n_boot: int = DEFAULT_N_BOOT, seed: int = SEED) -> dict:
    """Compute source_id-grouped 95% CIs for README §1 baselines from cached parquet scores."""
    ppl_clf, thresholds, _ = load_raid_models_and_thresholds()
    raid = pd.read_json(ROOT / "data" / "raid_sample.jsonl", lines=True)
    raid = raid[raid.generation.str.split().str.len() >= 50].reset_index(drop=True)
    raid["y"] = (raid.model != "human").astype(int)

    ppl_df = pd.read_parquet(ROOT / "data" / "ppl_features.parquet")
    bino_df = pd.read_parquet(ROOT / "data" / "binoculars_scores.parquet")
    rob_df = pd.read_parquet(ROOT / "data" / "roberta_scores.parquet")

    raid[PPL_FEATURES] = ppl_df[PPL_FEATURES]
    raid["bino_ai"] = -bino_df["score"]
    clean = raid[raid.attack == "none"]
    para_all = raid[raid.attack == "paraphrase"].reset_index(drop=True)
    train, test = train_test_split(
        clean, test_size=0.3, stratify=clean.y.astype(str) + clean.domain, random_state=SEED
    )
    test = test.reset_index(drop=True)
    para_513 = para_all[~para_all.source_id.isin(train.source_id)].reset_index(drop=True)

    s_test = {
        "ppl_lr": ppl_clf.predict_proba(test[PPL_FEATURES])[:, 1],
        "binoculars": test.bino_ai.to_numpy(dtype=np.float64),
        "distilroberta": rob_df[rob_df.set == "test"].set_index("id").loc[test.id, "score"].to_numpy(dtype=np.float64),
    }
    s_para_all = {
        "ppl_lr": ppl_clf.predict_proba(para_all[PPL_FEATURES])[:, 1],
        "binoculars": para_all.bino_ai.to_numpy(dtype=np.float64),
    }
    s_para_513 = {
        "ppl_lr": ppl_clf.predict_proba(para_513[PPL_FEATURES])[:, 1],
        "binoculars": para_513.bino_ai.to_numpy(dtype=np.float64),
        "distilroberta": rob_df[rob_df.set == "paraphrase"].set_index("id").loc[para_513.id, "score"].to_numpy(dtype=np.float64),
    }

    y_t = test.y.to_numpy(dtype=np.int64)
    g_t = test.source_id.astype(str).to_numpy()
    y_p604 = para_all.y.to_numpy(dtype=np.int64)
    g_p604 = para_all.source_id.astype(str).to_numpy()
    y_p513 = para_513.y.to_numpy(dtype=np.int64)
    g_p513 = para_513.source_id.astype(str).to_numpy()

    detectors_out = {}
    for name in ("ppl_lr", "binoculars", "distilroberta"):
        thr = thresholds[name]["thr_1pct_fpr"]
        entry = {
            "frozen_thr_1pct_fpr": round(thr, 5),
            "clean_test": {
                "auroc": paired_group_bootstrap_ci(y_t, s_test[name], g_t, fast_auroc, n_boot=n_boot, seed=seed),
                "tpr_at_1pct_fpr": _rate_ci_on_class(
                    y_t, s_test[name], g_t, thr, target_class=1, n_boot=n_boot, seed=seed
                ),
            },
            "paraphrase_513": {
                "auroc": paired_group_bootstrap_ci(y_p513, s_para_513[name], g_p513, fast_auroc, n_boot=n_boot, seed=seed),
                "ai_recall_at_1pct_fpr": _rate_ci_on_class(
                    y_p513, s_para_513[name], g_p513, thr, target_class=1, n_boot=n_boot, seed=seed
                ),
                "human_flagged_at_1pct_fpr": _rate_ci_on_class(
                    y_p513, s_para_513[name], g_p513, thr, target_class=0, n_boot=n_boot, seed=seed
                ),
            },
        }
        if name in s_para_all:
            entry["paraphrase_604"] = {
                "auroc": paired_group_bootstrap_ci(y_p604, s_para_all[name], g_p604, fast_auroc, n_boot=n_boot, seed=seed),
                "ai_recall_at_1pct_fpr": _rate_ci_on_class(
                    y_p604, s_para_all[name], g_p604, thr, target_class=1, n_boot=n_boot, seed=seed
                ),
                "human_flagged_at_1pct_fpr": _rate_ci_on_class(
                    y_p604, s_para_all[name], g_p604, thr, target_class=0, n_boot=n_boot, seed=seed
                ),
            }
        detectors_out[name] = entry

    pairs_clean = {}
    pairs_para513 = {}
    for b, a in (("distilroberta", "ppl_lr"), ("ppl_lr", "binoculars"), ("binoculars", "distilroberta")):
        k = f"{b}_minus_{a}"
        pairs_clean[k] = {
            "auroc": paired_group_bootstrap_diff_ci(y_t, s_test[a], s_test[b], g_t, fast_auroc, n_boot=n_boot, seed=seed),
            "tpr_at_1pct_fpr": _paired_diff_rate_at_thrs(
                y_t,
                s_test[a],
                thresholds[a]["thr_1pct_fpr"],
                s_test[b],
                thresholds[b]["thr_1pct_fpr"],
                g_t,
                target_class=1,
                n_boot=n_boot,
                seed=seed,
            ),
        }
        pairs_para513[k] = {
            "auroc": paired_group_bootstrap_diff_ci(
                y_p513, s_para_513[a], s_para_513[b], g_p513, fast_auroc, n_boot=n_boot, seed=seed
            ),
            "ai_recall_at_1pct_fpr": _paired_diff_rate_at_thrs(
                y_p513,
                s_para_513[a],
                thresholds[a]["thr_1pct_fpr"],
                s_para_513[b],
                thresholds[b]["thr_1pct_fpr"],
                g_p513,
                target_class=1,
                n_boot=n_boot,
                seed=seed,
            ),
        }

    return {
        "n_test": int(len(test)),
        "n_paraphrase_604": int(len(para_all)),
        "n_paraphrase_513": int(len(para_513)),
        "detectors": detectors_out,
        "pairwise_diffs_clean": pairs_clean,
        "pairwise_diffs_paraphrase_513": pairs_para513,
    }


def audit_raid_expanded_paraphrase_confound() -> dict:
    """Document the raid_expanded paraphrase_test domain confound and cached-score coverage."""
    re_df = pd.read_json(ROOT / "data" / "raid_expanded.jsonl", lines=True)
    para = re_df[re_df["split"] == "paraphrase_test"].reset_index(drop=True)
    zs05_ids = set(pd.read_parquet(ROOT / "data" / "zeroshot_0.5b_scores.parquet")["id"].astype(str))
    by_dom = {}
    for dom in sorted(para["domain"].unique()):
        sub = para[para["domain"] == dom]
        by_dom[dom] = {
            "human": int((sub["y"] == 0).sum()),
            "ai": int((sub["y"] == 1).sum()),
            "cached_in_zeroshot_0.5b": int(sub["raw_id"].astype(str).isin(zs05_ids).sum()),
        }
    matched = para[para["domain"].isin(["abstracts", "reviews"])]
    return {
        "total_n": int(len(para)),
        "human_n": int((para["y"] == 0).sum()),
        "ai_n": int((para["y"] == 1).sum()),
        "cached_in_zeroshot_parquet": int(para["raw_id"].astype(str).isin(zs05_ids).sum()),
        "human_present_domains": sorted(para.loc[para["y"] == 0, "domain"].unique().tolist()),
        "ai_only_domains": sorted(set(para.loc[para["y"] == 1, "domain"]) - set(para.loc[para["y"] == 0, "domain"])),
        "domain_matched_subset_n": int(len(matched)),
        "domain_matched_subset_human": int((matched["y"] == 0).sum()),
        "domain_matched_subset_ai": int((matched["y"] == 1).sum()),
        "by_domain": by_dom,
        "evaluation_rule": (
            "Do not compute an unadjusted 6-domain pooled AUROC on raid_expanded paraphrase_test; "
            "report domain-matched abstracts+reviews AUROC/recall and per-domain AI recall once scored in AD-16."
        ),
    }


# ---------------------------------------------------------------------------
# Task 5: Formatting-only shortcut probe (raw vs hygiene.clean_hygiene())
# ---------------------------------------------------------------------------


def extract_formatting_features(text: str) -> dict[str, float]:
    """Extract pure formatting/surface features (zero lexical or semantic signals)."""
    if not isinstance(text, str) or not text:
        return {k: 0.0 for k in FORMATTING_FEATURES}
    n_chars = max(len(text), 1)
    nl_count = len(LINEBREAK_RE.findall(text))
    dbl_nl_count = len(DOUBLE_NEWLINE_RE.findall(text))
    curly = sum(1 for ch in text if ch in CURLY_QUOTES)
    straight = sum(1 for ch in text if ch in STRAIGHT_QUOTES)
    dbl_spaces = len(DOUBLE_SPACE_RE.findall(text))
    trailing_ws_lines = sum(1 for ln in text.splitlines() if ln != ln.rstrip(" \t"))
    space_punct = len(SPACE_BEFORE_PUNCT_RE.findall(text))
    non_ascii = sum(1 for ch in text if ord(ch) >= 128)
    return {
        "newline_count": float(nl_count),
        "newline_density": float(nl_count / n_chars),
        "double_newline_count": float(dbl_nl_count),
        "curly_quote_density": float(curly / n_chars),
        "straight_quote_density": float(straight / n_chars),
        "curly_quote_share": float(curly / (curly + straight)) if (curly + straight) > 0 else 0.0,
        "double_space_count": float(dbl_spaces),
        "trailing_whitespace_lines": float(trailing_ws_lines),
        "space_before_punct_count": float(space_punct),
        "non_ascii_ratio": float(non_ascii / n_chars),
    }


def _feature_matrix(texts: list[str]) -> np.ndarray:
    rows = [[extract_formatting_features(t)[k] for k in FORMATTING_FEATURES] for t in texts]
    return np.asarray(rows, dtype=np.float64)


def run_formatting_probe(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = SEED,
) -> dict:
    """Train formatting-only LR on train_df and evaluate raw vs hygiene AUROC + CIs on test_df."""
    y_train = train_df["y"].to_numpy(dtype=np.int64)
    y_test = test_df["y"].to_numpy(dtype=np.int64)
    g_test = test_df["source_id"].astype(str).to_numpy()
    dom_test = test_df["domain"].astype(str).to_numpy()

    out: dict[str, dict] = {}
    test_scores: dict[str, np.ndarray] = {}

    cond_specs = [("raw", "raw_text"), ("hygiene", "clean_text")]
    if "collapsed_text" in train_df.columns and "collapsed_text" in test_df.columns:
        cond_specs.append(("hygiene_collapse_newlines", "collapsed_text"))

    for cond, col in cond_specs:
        x_tr = _feature_matrix(train_df[col].astype(str).tolist())
        x_te = _feature_matrix(test_df[col].astype(str).tolist())
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        clf.fit(x_tr, y_train)
        scores = clf.decision_function(x_te).astype(np.float64)
        test_scores[cond] = scores

        coefs = clf[-1].coef_[0]
        weights = sorted(
            [
                {
                    "feature": name,
                    "weight": round(float(w), 4),
                    "abs_weight": round(abs(float(w)), 4),
                    "test_human_mean": round(float(x_te[y_test == 0, j].mean()), 5),
                    "test_ai_mean": round(float(x_te[y_test == 1, j].mean()), 5),
                }
                for j, (name, w) in enumerate(zip(FORMATTING_FEATURES, coefs))
            ],
            key=lambda item: item["abs_weight"],
            reverse=True,
        )

        by_dom = {}
        for dom in sorted(np.unique(dom_test).tolist()):
            dm = dom_test == dom
            by_dom[dom] = {
                "n": int(dm.sum()),
                "n_human": int((y_test[dm] == 0).sum()),
                "n_ai": int((y_test[dm] == 1).sum()),
                **paired_group_bootstrap_ci(
                    y_test[dm], scores[dm], g_test[dm], fast_auroc, n_boot=n_boot, seed=seed
                ),
            }

        out[cond] = {
            "overall": paired_group_bootstrap_ci(y_test, scores, g_test, fast_auroc, n_boot=n_boot, seed=seed),
            "by_domain": by_dom,
            "top_feature_weights": weights,
        }

    # Paired bootstrap delta: hygiene - raw.
    delta_by_dom = {}
    for dom in sorted(np.unique(dom_test).tolist()):
        dm = dom_test == dom
        delta_by_dom[dom] = paired_group_bootstrap_diff_ci(
            y_test[dm], test_scores["raw"][dm], test_scores["hygiene"][dm], g_test[dm], fast_auroc, n_boot=n_boot, seed=seed
        )

    out["hygiene_minus_raw"] = {
        "overall": paired_group_bootstrap_diff_ci(
            y_test, test_scores["raw"], test_scores["hygiene"], g_test, fast_auroc, n_boot=n_boot, seed=seed
        ),
        "by_domain": delta_by_dom,
    }
    if "hygiene_collapse_newlines" in test_scores:
        collapse_delta_by_dom = {}
        for dom in sorted(np.unique(dom_test).tolist()):
            dm = dom_test == dom
            collapse_delta_by_dom[dom] = paired_group_bootstrap_diff_ci(
                y_test[dm],
                test_scores["raw"][dm],
                test_scores["hygiene_collapse_newlines"][dm],
                g_test[dm],
                fast_auroc,
                n_boot=n_boot,
                seed=seed,
            )
        out["hygiene_collapse_newlines_minus_raw"] = {
            "overall": paired_group_bootstrap_diff_ci(
                y_test,
                test_scores["raw"],
                test_scores["hygiene_collapse_newlines"],
                g_test,
                fast_auroc,
                n_boot=n_boot,
                seed=seed,
            ),
            "by_domain": collapse_delta_by_dom,
        }
    out["split_sizes"] = {
        "train_n": int(len(train_df)),
        "train_human": int((y_train == 0).sum()),
        "train_ai": int((y_train == 1).sum()),
        "test_n": int(len(test_df)),
        "test_human": int((y_test == 0).sum()),
        "test_ai": int((y_test == 1).sum()),
    }
    return out


def load_raid_expanded_with_raw_text() -> pd.DataFrame:
    """Join raid_expanded.jsonl with raw un-cleaned generation texts from data/v1_sources/."""
    df = pd.read_json(ROOT / "data" / "raid_expanded.jsonl", lines=True)
    needed = set(df["raw_id"].astype(str))
    raw_by_id: dict[str, str] = {}
    src_dir = ROOT / "data" / "v1_sources"
    for p in sorted(src_dir.glob("raid_*.jsonl")):
        if p.name == "raid_raw_candidates.jsonl":
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("id", ""))
            if rid in needed and rid not in raw_by_id:
                raw_by_id[rid] = str(r["generation"])

    missing = needed - set(raw_by_id)
    if missing:
        raise ValueError(f"missing {len(missing)} raw_ids in data/v1_sources/: {sorted(missing)[:5]}")

    df["raw_text"] = [raw_by_id[str(rid)] for rid in df["raw_id"]]
    # Verify exact parity with hygiene.clean_hygiene() on every row, and compute collapsed-newline text.
    mismatches = 0
    collapsed: list[str] = []
    for raw_t, clean_t in zip(df["raw_text"], df["clean_text"]):
        if hygiene.clean_hygiene(raw_t).cleaned_text.strip() != clean_t:
            mismatches += 1
        collapsed.append(hygiene.clean_hygiene(raw_t, collapse_newlines=True).cleaned_text.strip())
    if mismatches:
        raise ValueError(f"hygiene parity mismatch on {mismatches} raid_expanded rows")
    df["collapsed_text"] = collapsed
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-AD-16 statistical validity audit (Tasks 3-5)")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--only-formatting-probe", action="store_true")
    args = parser.parse_args()

    if not args.only_formatting_probe:
        print(f"[audit] computing paired group bootstrap CIs (n_boot={args.n_boot}, seed={args.seed})...")
        ci_report = {
            "seed": args.seed,
            "n_boot": args.n_boot,
            "resample_unit": "source_id",
            "ad44_zeroshot_scaling": compute_ad44_bootstrap_cis(n_boot=args.n_boot, seed=args.seed),
            "legacy_raid_baselines": compute_legacy_baseline_bootstrap_cis(n_boot=args.n_boot, seed=args.seed),
            "raid_expanded_paraphrase_confound": audit_raid_expanded_paraphrase_confound(),
        }
        _write_text_atomic(json.dumps(ci_report, indent=2, allow_nan=False) + "\n", CI_RESULTS_OUT)
        print(f"[audit] wrote {CI_RESULTS_OUT}")

    print("[audit] running formatting-only shortcut probe on raid_expanded (raw vs hygiene)...")
    re_df = load_raid_expanded_with_raw_text()
    train_all = re_df[re_df["split"] == "train"].reset_index(drop=True)
    test_all = re_df[re_df["split"] == "test"].reset_index(drop=True)
    train_clean = train_all[train_all["attack"] == "none"].reset_index(drop=True)
    test_clean = test_all[test_all["attack"] == "none"].reset_index(drop=True)

    probe_report = {
        "seed": args.seed,
        "n_boot": args.n_boot,
        "resample_unit": "source_id",
        "features": list(FORMATTING_FEATURES),
        "hygiene_parity_verified": True,
        "all_train_test": run_formatting_probe(train_all, test_all, n_boot=args.n_boot, seed=args.seed),
        "clean_only_attack_none": run_formatting_probe(train_clean, test_clean, n_boot=args.n_boot, seed=args.seed),
    }
    _write_text_atomic(json.dumps(probe_report, indent=2, allow_nan=False) + "\n", FORMAT_PROBE_OUT)
    print(f"[audit] wrote {FORMAT_PROBE_OUT}")


if __name__ == "__main__":
    main()
