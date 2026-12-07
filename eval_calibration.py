"""AD-16 & AD-39: v1 calibration pipeline, clean DistilRoBERTa stand-in, and ablation runner.

Implements the frozen AD-16 calibration spec (`docs/ad16_calibration_spec.md`):
  1. Zero-shot observer/performer pair (Qwen2.5-0.5B default; --scale 1.5b supported) via
     zeroshot.py with provenance-checked atomic 200-doc checkpoints on all 8,125 AD-14 docs.
  2. Clean v1 DistilRoBERTa stand-in trained strictly on `raid_expanded` `train` (`attack == "none"`,
     1,558 rows across 6 domains, 0 leak; saved separately to `models/distilroberta_v1_clean/`
     without modifying legacy `models/distilroberta/`), normalized with
     `hygiene.clean_hygiene(text, collapse_newlines=True)` so it cannot exploit RAID's `\\n\\n`
     paragraph-break shortcut (Task 5 formatting probe), producing raw logits and 768-dim
     mean-pooled last hidden embeddings.
  3. Temperature scaling fit strictly on `raid_expanded` `val_cal` (`attack == "none"`, 502 rows);
     three-stratum Mondrian conformal calibrators (`academic_stem = 749`, `student_l2 = 976`,
     `general = 900`), `log(word_count)` location-scale standardizers (Option 2A), score-averaging
     normalizers, and partial-Mahalanobis OOD thresholds fit strictly on `>= 150`-word
     `calibration_pool` (`cal`) documents.
  4. Locked evaluation across `locked_ood_test` (`>= 150`-word ship gate + all docs), `test` clean
     and non-paraphrase attacks, and domain-matched `paraphrase_test` (`abstracts + reviews` +
     per-domain across all 6 domains; never an unadjusted 6-domain pooled paraphrase AUROC).

Caches:
  - data/v1_zeroshot_<scale>_scores.parquet (+ .meta.json)
  - data/v1_distilroberta_scores.parquet (+ .meta.json)
  - data/v1_distilroberta_embeddings.npz (+ .meta.json)
  - data/v1_pretrained_roberta_embeddings.npz (+ .meta.json)
  - models/distilroberta_v1_clean/
Output:
  - results/calibration_ablations.json
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from baseline_ppl import DEVICE, ROOT, SEED
import calibrate as cal
from eval_pre2022_human import _clear_mps
from eval_validity_audit import (
    DEFAULT_N_BOOT,
    fast_auroc,
    paired_group_bootstrap_ci,
    paired_group_bootstrap_diff_ci,
)
from eval_zeroshot_scaling import (
    MODEL_PAIRS,
    _meta_path,
    _read_meta,
    _write_parquet_atomic,
    _write_text_atomic,
    clopper_pearson_upper,
    compute_corpus_sha256,
    score_or_load_scale,
)
import hygiene
import zeroshot as zs

CAL_POOL_PATH = ROOT / "data" / "calibration_pool.jsonl"
RAID_EXPANDED_PATH = ROOT / "data" / "raid_expanded.jsonl"
V1_ROBERTA_DIR = ROOT / "models" / "distilroberta_v1_clean"
RESULTS_OUT = ROOT / "results" / "calibration_ablations.json"

ROBERTA_BASE = "distilroberta-base"
ROBERTA_MAX_LEN = 256
ROBERTA_TRAIN_BATCH = 16
ROBERTA_EVAL_BATCH = 32
ROBERTA_EPOCHS = 3
ROBERTA_LR = 2e-5

EXPECTED_V1_CAL_150PLUS_COUNTS: dict[str, int] = {
    "academic_stem": 749,
    "general": 900,
    "student_l2": 976,
}

PARAPHRASE_MATCHED_DOMAINS: tuple[str, ...] = ("abstracts", "reviews")

DOMAIN_TO_STRATUM: dict[str, str] = {
    "abstracts": "academic_stem",
    "books": "general",
    "news": "general",
    "reddit": "general",
    "reviews": "general",
    "wiki": "general",
}


def map_raid_domain_to_stratum(domain: str) -> str:
    """Map an expanded RAID prose domain to its AD-16 calibration stratum."""
    if domain not in DOMAIN_TO_STRATUM:
        raise ValueError(f"unknown RAID domain {domain!r}; expected one of {sorted(DOMAIN_TO_STRATUM)}")
    return DOMAIN_TO_STRATUM[domain]


def normalize_for_roberta(text: str) -> str:
    """Normalize text for v1 supervised Transformer so it cannot exploit RAID \\n\\n breaks."""
    return hygiene.clean_hygiene(text, collapse_newlines=True).cleaned_text.strip()


def ellipse_proficiency_band(overall_score: float) -> str:
    """Bucket ELLIPSE holistic proficiency score (1.0-5.0) into three balanced bands."""
    val = float(overall_score)
    if val <= 2.5:
        return "low_1.5_2.5"
    if val <= 3.0:
        return "mid_3.0"
    return "high_3.5_5.0"


def load_v1_datasets(
    cal_path: Path = CAL_POOL_PATH,
    raid_path: Path = RAID_EXPANDED_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load AD-14 calibration pool and expanded RAID, asserting strict split & ID invariants."""
    cal_df = pd.read_json(cal_path, lines=True)
    raid_df = pd.read_json(raid_path, lines=True)

    if not cal_df["id"].is_unique or not raid_df["id"].is_unique:
        raise ValueError("duplicate IDs detected inside calibration_pool or raid_expanded")
    id_overlap = set(cal_df["id"]) & set(raid_df["id"])
    if id_overlap:
        raise ValueError(f"ID overlap between calibration_pool and raid_expanded: {len(id_overlap)}")

    split_sources: dict[str, set[str]] = {}
    for sp, g in raid_df.groupby("split"):
        split_sources[str(sp)] = set(g["source_id"].astype(str))
    for a, b in (
        ("train", "val_cal"),
        ("train", "test"),
        ("val_cal", "test"),
        ("train", "paraphrase_test"),
        ("val_cal", "paraphrase_test"),
    ):
        shared = split_sources.get(a, set()) & split_sources.get(b, set())
        if shared:
            raise ValueError(f"source_id leakage between raid_expanded splits {a} and {b}: {len(shared)}")

    raid_df["stratum"] = [map_raid_domain_to_stratum(str(d)) for d in raid_df["domain"]]
    return cal_df.reset_index(drop=True), raid_df.reset_index(drop=True)


def _write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp.npz")
    try:
        np.savez(tmp_path, **arrays)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def score_or_load_v1_zeroshot(
    scale: str,
    doc_ids: list[str],
    texts: list[str],
    *,
    data_dir: Path | None = None,
    batch_size: int | None = None,
    max_length: int = 512,
    checkpoint_every: int = 200,
) -> tuple[pd.DataFrame, float | None, str]:
    """Score all v1 pool documents with one zero-shot pair, reusing score_or_load_scale checkpoints."""
    return score_or_load_scale(
        scale,
        doc_ids,
        texts,
        data_dir=data_dir,
        cache_prefix="v1_zeroshot",
        batch_size=batch_size,
        max_length=max_length,
        checkpoint_every=checkpoint_every,
    )


def _roberta_batches(texts: list[str], labels: np.ndarray | None, batch_size: int, *, shuffle: bool, rng):
    idx = rng.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for i in range(0, len(idx), batch_size):
        j = idx[i : i + batch_size]
        yield [texts[k] for k in j], (None if labels is None else torch.tensor(labels[j], dtype=torch.long))


@torch.no_grad()
def score_and_embed_roberta(
    texts: list[str],
    tok,
    model,
    *,
    device: str = DEVICE,
    batch_size: int = ROBERTA_EVAL_BATCH,
    max_length: int = ROBERTA_MAX_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (logit_margins [N], mean_pooled_last_hidden [N, D]) in a single inference pass."""
    model.eval()
    margins: list[np.ndarray] = []
    embeds: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        xb = texts[start : start + batch_size]
        enc = tok(xb, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        logits = out.logits.float()
        margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy().astype(np.float64))

        hidden = out.hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = (hidden * mask).sum(dim=1) / denom
        embeds.append(pooled.cpu().numpy().astype(np.float32))
        del enc, out, logits, hidden, mask, pooled
    return np.concatenate(margins, axis=0), np.concatenate(embeds, axis=0)


def train_or_load_v1_roberta(
    train_df: pd.DataFrame,
    doc_ids: list[str],
    texts: list[str],
    *,
    model_dir: Path = V1_ROBERTA_DIR,
    data_dir: Path | None = None,
    seed: int = SEED,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Train clean v1 DistilRoBERTa (collapse_newlines=True) on clean raid_expanded train and score/embed all docs."""
    out_dir = (ROOT / "data") if data_dir is None else data_dir
    scores_path = out_dir / "v1_distilroberta_scores.parquet"
    embeds_path = out_dir / "v1_distilroberta_embeddings.npz"
    train_ids = train_df["id"].astype(str).tolist()
    train_texts = [normalize_for_roberta(str(t)) for t in train_df["clean_text"].tolist()]
    infer_texts = [normalize_for_roberta(str(t)) for t in texts]
    train_labels = train_df["y"].to_numpy(dtype=np.int64)

    train_sha = compute_corpus_sha256(train_ids, train_texts)
    corpus_sha = compute_corpus_sha256(doc_ids, infer_texts)
    expected_meta = {
        "base_model": ROBERTA_BASE,
        "collapse_newlines": True,
        "max_length": ROBERTA_MAX_LEN,
        "epochs": ROBERTA_EPOCHS,
        "lr": ROBERTA_LR,
        "seed": seed,
        "train_n": len(train_df),
        "train_sha256": train_sha,
        "corpus_sha256": corpus_sha,
        "doc_count": len(doc_ids),
    }

    if scores_path.exists() and embeds_path.exists():
        s_meta = _read_meta(scores_path)
        e_meta = _read_meta(embeds_path)
        if s_meta == expected_meta and e_meta == expected_meta:
            s_df = pd.read_parquet(scores_path).reset_index(drop=True)
            with np.load(embeds_path) as zf:
                emb = np.asarray(zf["embeddings"], dtype=np.float32)
            if (
                list(s_df.columns) == ["id", "logit_margin"]
                and s_df["id"].tolist() == doc_ids
                and np.isfinite(s_df["logit_margin"].to_numpy(dtype=np.float64)).all()
                and emb.shape[0] == len(doc_ids)
                and np.isfinite(emb).all()
            ):
                print(f"[v1-roberta] loaded verified cache ({len(s_df)} docs, emb_dim={emb.shape[1]})")
                return s_df, emb, {
                    "cached": True,
                    "collapse_newlines": True,
                    "train_n": len(train_df),
                    "emb_dim": int(emb.shape[1]),
                }

    model_meta_path = model_dir / "v1_train_meta.json"
    model_expected = {
        "base_model": ROBERTA_BASE,
        "collapse_newlines": True,
        "max_length": ROBERTA_MAX_LEN,
        "epochs": ROBERTA_EPOCHS,
        "lr": ROBERTA_LR,
        "seed": seed,
        "train_n": len(train_df),
        "train_sha256": train_sha,
    }
    train_elapsed: float | None = None
    epoch_losses: list[float] = []

    if model_dir.exists() and model_meta_path.exists():
        try:
            saved_m = json.loads(model_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved_m = None
    else:
        saved_m = None

    tok = model = None
    try:
        if saved_m == model_expected:
            print(f"[v1-roberta] loading verified checkpoint {model_dir}...")
            tok = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE).eval()
        else:
            print(
                f"[v1-roberta] training clean {ROBERTA_BASE} (collapse_newlines=True) on "
                f"{len(train_df)} train rows on {DEVICE}..."
            )
            t0 = time.perf_counter()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            tok = AutoTokenizer.from_pretrained(ROBERTA_BASE)
            model = AutoModelForSequenceClassification.from_pretrained(ROBERTA_BASE, num_labels=2).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=ROBERTA_LR)
            for ep in range(ROBERTA_EPOCHS):
                model.train()
                losses = []
                for xb, yb in _roberta_batches(train_texts, train_labels, ROBERTA_TRAIN_BATCH, shuffle=True, rng=rng):
                    enc = tok(xb, truncation=True, max_length=ROBERTA_MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
                    loss = model(**enc, labels=yb.to(DEVICE)).loss
                    loss.backward()
                    opt.step()
                    opt.zero_grad()
                    losses.append(float(loss.item()))
                ep_loss = round(float(np.mean(losses)), 4)
                epoch_losses.append(ep_loss)
                print(f"  [v1-roberta] epoch {ep + 1}/{ROBERTA_EPOCHS}: loss={ep_loss:.4f}", flush=True)
            train_elapsed = round(time.perf_counter() - t0, 1)
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            _write_text_atomic(json.dumps(model_expected, indent=2) + "\n", model_meta_path)
            _clear_mps()

        t_inf = time.perf_counter()
        margins, emb = score_and_embed_roberta(infer_texts, tok, model, device=DEVICE)
        inf_elapsed = round(time.perf_counter() - t_inf, 1)
    finally:
        del tok, model
        _clear_mps()

    s_df = pd.DataFrame({"id": doc_ids, "logit_margin": margins})
    meta_json = json.dumps(expected_meta, indent=2) + "\n"
    _meta_path(scores_path).unlink(missing_ok=True)
    _write_parquet_atomic(s_df, scores_path)
    _write_text_atomic(meta_json, _meta_path(scores_path))

    _meta_path(embeds_path).unlink(missing_ok=True)
    _write_npz_atomic(embeds_path, embeddings=emb)
    _write_text_atomic(meta_json, _meta_path(embeds_path))
    print(f"[v1-roberta] scored & embedded {len(s_df)} docs in {inf_elapsed}s -> {scores_path}")
    return s_df, emb, {
        "cached": False,
        "collapse_newlines": True,
        "train_n": len(train_df),
        "train_elapsed_seconds": train_elapsed,
        "infer_elapsed_seconds": inf_elapsed,
        "epoch_losses": epoch_losses,
        "emb_dim": int(emb.shape[1]),
    }


@torch.no_grad()
def embed_pretrained_roberta(
    texts: list[str],
    tok,
    model,
    *,
    device: str = DEVICE,
    batch_size: int = ROBERTA_EVAL_BATCH,
    max_length: int = ROBERTA_MAX_LEN,
) -> np.ndarray:
    """Return attention-masked mean-pooled last hidden states [N, D] from a frozen pretrained encoder."""
    model.eval()
    embeds: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        xb = texts[start : start + batch_size]
        enc = tok(xb, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
        out = model(**enc)
        hidden = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = (hidden * mask).sum(dim=1) / denom
        embeds.append(pooled.cpu().numpy().astype(np.float32))
        del enc, out, hidden, mask, pooled
    return np.concatenate(embeds, axis=0)


def extract_or_load_pretrained_roberta_embeddings(
    doc_ids: list[str],
    texts: list[str],
    *,
    data_dir: Path | None = None,
) -> tuple[np.ndarray, dict]:
    """Extract (or load verified cache of) frozen pretrained distilroberta-base embeddings for OOD gating."""
    out_dir = (ROOT / "data") if data_dir is None else data_dir
    embeds_path = out_dir / "v1_pretrained_roberta_embeddings.npz"
    infer_texts = [normalize_for_roberta(str(t)) for t in texts]
    corpus_sha = compute_corpus_sha256(doc_ids, infer_texts)
    expected_meta = {
        "base_model": ROBERTA_BASE,
        "frozen_pretrained": True,
        "collapse_newlines": True,
        "max_length": ROBERTA_MAX_LEN,
        "corpus_sha256": corpus_sha,
        "doc_count": len(doc_ids),
    }

    if embeds_path.exists():
        e_meta = _read_meta(embeds_path)
        if e_meta == expected_meta:
            with np.load(embeds_path) as zf:
                emb = np.asarray(zf["embeddings"], dtype=np.float32)
            if emb.shape[0] == len(doc_ids) and np.isfinite(emb).all():
                print(f"[v1-ood-emb] loaded verified pretrained cache ({len(emb)} docs, emb_dim={emb.shape[1]})")
                return emb, {"cached": True, "base_model": ROBERTA_BASE, "frozen_pretrained": True, "emb_dim": int(emb.shape[1])}

    print(f"[v1-ood-emb] extracting frozen pretrained {ROBERTA_BASE} embeddings for {len(doc_ids)} docs on {DEVICE}...")
    tok = model = None
    try:
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(ROBERTA_BASE)
        model = AutoModel.from_pretrained(ROBERTA_BASE).to(DEVICE).eval()
        emb = embed_pretrained_roberta(infer_texts, tok, model, device=DEVICE)
        elapsed = round(time.perf_counter() - t0, 1)
    finally:
        del tok, model
        _clear_mps()

    meta_json = json.dumps(expected_meta, indent=2) + "\n"
    _meta_path(embeds_path).unlink(missing_ok=True)
    _write_npz_atomic(embeds_path, embeddings=emb)
    _write_text_atomic(meta_json, _meta_path(embeds_path))
    print(f"[v1-ood-emb] extracted {len(emb)} embeddings in {elapsed}s -> {embeds_path}")
    return emb, {
        "cached": False,
        "base_model": ROBERTA_BASE,
        "frozen_pretrained": True,
        "elapsed_seconds": elapsed,
        "emb_dim": int(emb.shape[1]),
    }


# ---------------------------------------------------------------------------
# Evaluation and AD-39 ablation helpers (pure, unit-tested)
# ---------------------------------------------------------------------------


def _rate_with_cp95(k: int, n: int) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "cp_95_upper": None}
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(k / n, 4),
        "cp_95_upper": round(clopper_pearson_upper(k, n), 4),
    }


def _safe_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict:
    n_groups = len(set(np.asarray(groups, dtype=str).tolist()))
    if n_groups < 2 or len(np.unique(y)) < 2:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n_groups": int(n_groups)}
    return paired_group_bootstrap_ci(y, scores, groups, fast_auroc, n_boot=n_boot, seed=seed)


def _safe_auroc_diff_ci(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict:
    n_groups = len(set(np.asarray(groups, dtype=str).tolist()))
    if n_groups < 2 or len(np.unique(y)) < 2:
        return {"diff": None, "ci_low": None, "ci_high": None, "excludes_zero": False, "n_groups": int(n_groups)}
    return paired_group_bootstrap_diff_ci(y, scores_a, scores_b, groups, fast_auroc, n_boot=n_boot, seed=seed)


def _indicator_rate_ci(
    indicators: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict | None:
    if len(indicators) == 0:
        return None
    n_groups = len(set(np.asarray(groups, dtype=str).tolist()))
    if n_groups < 2:
        return {"estimate": round(float(indicators.mean()), 4), "ci_low": None, "ci_high": None, "n_groups": int(n_groups)}
    dummy_y = np.zeros(len(indicators), dtype=np.int64)
    return paired_group_bootstrap_ci(
        dummy_y,
        indicators.astype(np.float64),
        groups,
        lambda _yb, sb: float(sb.mean()),
        n_boot=n_boot,
        seed=seed,
        require_both_classes=False,
    )


def _paired_indicator_diff_ci(
    ind_a: np.ndarray,
    ind_b: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict | None:
    if len(ind_a) == 0 or len(ind_a) != len(ind_b):
        return None
    n_groups = len(set(np.asarray(groups, dtype=str).tolist()))
    if n_groups < 2:
        return None
    dummy_y = np.zeros(len(ind_a), dtype=np.int64)
    return paired_group_bootstrap_diff_ci(
        dummy_y,
        ind_a.astype(np.float64),
        ind_b.astype(np.float64),
        groups,
        lambda _yb, sb: float(sb.mean()),
        n_boot=n_boot,
        seed=seed,
        require_both_classes=False,
    )


def evaluate_single_family_conformal(
    df: pd.DataFrame,
    scores: np.ndarray,
    calibrator: cal.MondrianConformalCalibrator,
    *,
    alpha: float,
    mode: cal.ConformalMode = "stratum_covariate",
    length_gate: bool = True,
    alpha_short: float = 0.002,
    ood_gate: cal.PartialMahalanobisOOD | None = None,
    embeddings: np.ndarray | None = None,
) -> tuple[dict, list[str]]:
    """Evaluate a single detector family via evaluate_cross_family_pipeline with identical pre-scoring gates."""
    single_cfg = cal.DecisionConfig(alpha_ai=alpha, alpha_short=alpha_short)
    return evaluate_cross_family_pipeline(
        df,
        scores,
        scores,
        calibrator,
        calibrator,
        mode=mode,
        config=single_cfg,
        ood_gate=ood_gate,
        embeddings=embeddings,
        apply_length_gate=length_gate,
    )


def evaluate_cross_family_pipeline(
    df: pd.DataFrame,
    scores_z: np.ndarray,
    scores_t: np.ndarray,
    cal_z: cal.MondrianConformalCalibrator,
    cal_t: cal.MondrianConformalCalibrator,
    *,
    mode: cal.ConformalMode = "stratum_covariate",
    config: cal.DecisionConfig = cal.DecisionConfig(),
    ood_gate: cal.PartialMahalanobisOOD | None = None,
    embeddings: np.ndarray | None = None,
    apply_length_gate: bool = True,
) -> tuple[dict, list[str]]:
    """Run the full AD-16 decision layer over a dataframe via calibrate.decide_verdict."""
    verdicts: list[str] = []
    ood_flags = 0

    eff_cfg = (
        config
        if apply_length_gate
        else cal.DecisionConfig(
            min_words=1,
            long_text_words=2,
            alpha_ai=config.alpha_ai,
            alpha_short=config.alpha_ai,
            alpha_edit=config.alpha_edit,
            alpha_edit_support=config.alpha_edit_support,
            alpha_no_signal=config.alpha_no_signal,
        )
    )

    for i, row in enumerate(df.itertuples(index=False)):
        text = str(row.clean_text)
        stratum = str(row.stratum)
        wc = cal.count_words(text)
        h_notice = bool(getattr(row, "hygiene_notice", False))
        h_report = hygiene.HygieneReport(
            cleaned_text=text,
            invisible_count=0,
            confusable_count=0,
            nfkc_lookalike_count=0,
            total_anomalies=int(getattr(row, "hygiene_anomaly_count", 0)),
            integrity_notice=h_notice,
            integrity_message=hygiene.INTEGRITY_NOTICE_MESSAGE if h_notice else None,
        )

        ood_flagged = False
        ood_dist: float | None = None
        ood_thr: float | None = None
        pz_val: float | None = None
        pt_val: float | None = None
        if wc >= eff_cfg.min_words and cal.check_text_support(text).supported:
            if ood_gate is not None and embeddings is not None:
                ood_flagged, ood_dist, ood_thr = ood_gate.is_ood(embeddings[i], stratum)
            if not ood_flagged:
                pz = cal_z.p_value(float(scores_z[i]), stratum=stratum, word_count=max(1, wc), mode=mode)
                pt = cal_t.p_value(float(scores_t[i]), stratum=stratum, word_count=max(1, wc), mode=mode)
                pz_val, pt_val = pz.p_value, pt.p_value

        res = cal.decide_verdict(
            text,
            p_z=pz_val,
            p_t=pt_val,
            p_e=None,
            ood_flagged=ood_flagged,
            ood_distance=ood_dist,
            ood_threshold=ood_thr,
            hygiene_report=h_report,
            config=eff_cfg,
        )
        if res.verdict == cal.VERDICT_INCONCLUSIVE_OOD:
            ood_flags += 1
        verdicts.append(res.verdict)

    return summarize_verdicts(df, verdicts, ood_flagged_count=ood_flags), verdicts


def summarize_verdicts(
    df: pd.DataFrame,
    verdicts: list[str],
    *,
    ood_flagged_count: int | None = None,
    n_boot: int | None = None,
    seed: int = SEED,
) -> dict:
    """Compute FPR/TPR/abstention metrics with exact CP95 upper bounds and optional grouped bootstrap CIs."""
    v = np.asarray(verdicts)
    n = len(df)
    is_ai_verdict = v == cal.VERDICT_AI_GENERATED
    is_ai_edited = v == cal.VERDICT_AI_EDITED
    is_no_sig = v == cal.VERDICT_NO_STRONG_SIGNAL
    is_inc = v == cal.VERDICT_INCONCLUSIVE
    is_ood = v == cal.VERDICT_INCONCLUSIVE_OOD
    is_short = v == cal.VERDICT_INSUFFICIENT_TEXT
    is_unsup = v == cal.VERDICT_NOT_SUPPORTED
    is_abstained = is_inc | is_ood | is_short | is_unsup

    out: dict = {
        "n": int(n),
        "counts": {
            cal.VERDICT_AI_GENERATED: int(is_ai_verdict.sum()),
            cal.VERDICT_AI_EDITED: int(is_ai_edited.sum()),
            cal.VERDICT_NO_STRONG_SIGNAL: int(is_no_sig.sum()),
            cal.VERDICT_INCONCLUSIVE: int(is_inc.sum()),
            cal.VERDICT_INCONCLUSIVE_OOD: int(is_ood.sum()),
            cal.VERDICT_INSUFFICIENT_TEXT: int(is_short.sum()),
            cal.VERDICT_NOT_SUPPORTED: int(is_unsup.sum()),
        },
        "abstention_rate": round(float(is_abstained.mean()), 4) if n else None,
        "ood_flagged_count": int(is_ood.sum()) if ood_flagged_count is None else int(ood_flagged_count),
    }

    if "y" in df.columns:
        y = df["y"].to_numpy()
        h_mask = y == 0
        a_mask = y == 1
        h_n = int(h_mask.sum())
        a_n = int(a_mask.sum())
        h_fp = int((is_ai_verdict & h_mask).sum())
        a_tp = int((is_ai_verdict & a_mask).sum())
        a_scored_mask = a_mask & (~is_short) & (~is_unsup)
        a_scored_n = int(a_scored_mask.sum())
        out["human_fpr"] = _rate_with_cp95(h_fp, h_n)
        out["human_abstention_rate"] = round(float(is_abstained[h_mask].mean()), 4) if h_n else None
        out["ai_recall_all"] = _rate_with_cp95(a_tp, a_n)
        out["ai_recall_supported_150plus"] = _rate_with_cp95(int((is_ai_verdict & a_scored_mask).sum()), a_scored_n)
        out["ai_abstention_rate"] = round(float(is_abstained[a_mask].mean()), 4) if a_n else None
        if n_boot is not None and "source_id" in df.columns:
            groups = df["source_id"].astype(str).to_numpy()
            out["bootstrap_95_ci"] = {
                "human_fpr": _indicator_rate_ci(is_ai_verdict[h_mask], groups[h_mask], n_boot=n_boot, seed=seed),
                "ai_recall_all": _indicator_rate_ci(is_ai_verdict[a_mask], groups[a_mask], n_boot=n_boot, seed=seed),
                "ai_recall_supported_150plus": _indicator_rate_ci(
                    is_ai_verdict[a_scored_mask], groups[a_scored_mask], n_boot=n_boot, seed=seed
                ),
            }
    else:
        fp = int(is_ai_verdict.sum())
        out["human_fpr"] = _rate_with_cp95(fp, n)
        out["no_strong_signal_rate"] = round(float(is_no_sig.mean()), 4) if n else None
        out["passes_1pct_cp95_ship_gate"] = bool(n > 0 and clopper_pearson_upper(fp, n) <= 0.01)
    return out


def summarize_paraphrase_verdicts(
    para_df: pd.DataFrame,
    verdicts: list[str],
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict:
    """Summarize paraphrase_test strictly per Decision 3A (domain-matched abstracts+reviews + per-domain)."""
    v_arr = np.asarray(verdicts)
    matched_mask = para_df["domain"].isin(PARAPHRASE_MATCHED_DOMAINS).to_numpy()
    matched_df = para_df.loc[matched_mask].reset_index(drop=True)
    matched_v = v_arr[matched_mask].tolist()

    ai_mask = para_df["y"].to_numpy() == 1
    ai_df = para_df.loc[ai_mask].reset_index(drop=True)
    ai_v = v_arr[ai_mask].tolist()

    return {
        "domain_matched_abstracts_reviews": summarize_verdicts(matched_df, matched_v, n_boot=n_boot, seed=seed),
        "ai_only_all_domains": summarize_verdicts(ai_df, ai_v, n_boot=n_boot, seed=seed),
        "per_domain": _slice_eval_by_column(para_df, verdicts, "domain"),
    }


def build_score_average_baseline(
    cal_z: np.ndarray,
    cal_t: np.ndarray,
    val_clean_z: np.ndarray,
    val_clean_t: np.ndarray,
    val_clean_y: np.ndarray,
    temperature: float,
) -> dict:
    """Fit leakage-free z-score and probability averaging transforms on cal / val_cal only."""
    mu_z, sd_z = float(np.mean(cal_z)), max(float(np.std(cal_z)), 1e-12)
    mu_t, sd_t = float(np.mean(cal_t)), max(float(np.std(cal_t)), 1e-12)

    lr_z = LogisticRegression(max_iter=1000).fit(val_clean_z.reshape(-1, 1), val_clean_y)

    def z_avg(sz: np.ndarray, st: np.ndarray) -> np.ndarray:
        return 0.5 * ((sz - mu_z) / sd_z) + 0.5 * ((st - mu_t) / sd_t)

    def prob_avg(sz: np.ndarray, st: np.ndarray) -> np.ndarray:
        pz = lr_z.predict_proba(sz.reshape(-1, 1))[:, 1]
        pt = cal.scaled_probabilities(st, temperature)
        return 0.5 * pz + 0.5 * pt

    return {
        "z_avg_fn": z_avg,
        "prob_avg_fn": prob_avg,
        "cal_z_stats": {"mean": round(mu_z, 5), "std": round(sd_z, 5)},
        "cal_t_stats": {"mean": round(mu_t, 5), "std": round(sd_t, 5)},
    }


def _slice_eval_by_column(
    df: pd.DataFrame,
    verdicts: list[str],
    col: str,
) -> dict[str, dict]:
    v_arr = np.asarray(verdicts)
    out = {}
    for val in sorted(df[col].astype(str).unique()):
        mask = df[col].astype(str).to_numpy() == val
        out[val] = summarize_verdicts(df.loc[mask].reset_index(drop=True), v_arr[mask].tolist())
    return out


def _package_ood_summaries(ood_df: pd.DataFrame, verdicts: list[str]) -> dict:
    """Report both the >= 150-word v1 ship-gate summaries and full-split (all-length) summaries."""
    v_arr = np.asarray(verdicts)
    m150 = ood_df["word_count"].to_numpy() >= cal.MIN_WORDS_SUPPORTED
    ood_150 = ood_df.loc[m150].reset_index(drop=True)
    v_150 = v_arr[m150].tolist()
    return {
        "locked_ood_test_150plus_overall": summarize_verdicts(ood_150, v_150),
        "locked_ood_test_150plus_by_stratum": _slice_eval_by_column(ood_150, v_150, "stratum"),
        "locked_ood_test_all_overall": summarize_verdicts(ood_df, verdicts),
        "locked_ood_test_all_by_stratum": _slice_eval_by_column(ood_df, verdicts, "stratum"),
    }


def _paired_test_clean_recall_diff(
    test_clean: pd.DataFrame,
    verdicts_a: list[str],
    verdicts_b: list[str],
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict | None:
    """Paired source_id-grouped bootstrap 95% CI for AI recall (supported >=150w): B - A."""
    va = np.asarray(verdicts_a)
    vb = np.asarray(verdicts_b)
    y = test_clean["y"].to_numpy()
    wc = test_clean["word_count"].to_numpy()
    scored_ai = (y == 1) & (wc >= cal.MIN_WORDS_SUPPORTED) & (va != cal.VERDICT_NOT_SUPPORTED) & (vb != cal.VERDICT_NOT_SUPPORTED)
    if int(scored_ai.sum()) == 0:
        return None
    ind_a = (va[scored_ai] == cal.VERDICT_AI_GENERATED).astype(np.float64)
    ind_b = (vb[scored_ai] == cal.VERDICT_AI_GENERATED).astype(np.float64)
    groups = test_clean.loc[scored_ai, "source_id"].astype(str).to_numpy()
    return _paired_indicator_diff_ci(ind_a, ind_b, groups, n_boot=n_boot, seed=seed)


def _compute_paraphrase_raw_aurocs(
    para_test: pd.DataFrame,
    pa_sz: np.ndarray,
    pa_st: np.ndarray,
    *,
    n_boot: int,
    seed: int = SEED,
) -> dict:
    """Decision 3A: domain-matched abstracts+reviews AUROC + per-domain AUROC (never unadjusted 6-domain)."""
    matched_mask = para_test["domain"].isin(PARAPHRASE_MATCHED_DOMAINS).to_numpy()
    m_df = para_test.loc[matched_mask].reset_index(drop=True)
    m_y = m_df["y"].to_numpy(dtype=np.int64)
    m_g = m_df["source_id"].astype(str).to_numpy()
    m_sz = pa_sz[matched_mask]
    m_st = pa_st[matched_mask]

    per_domain: dict[str, dict] = {}
    for dom in sorted(para_test["domain"].astype(str).unique()):
        dm = para_test["domain"].astype(str).to_numpy() == dom
        dy = para_test.loc[dm, "y"].to_numpy(dtype=np.int64)
        dg = para_test.loc[dm, "source_id"].astype(str).to_numpy()
        n_h = int((dy == 0).sum())
        n_a = int((dy == 1).sum())
        if n_h > 0 and n_a > 0:
            per_domain[dom] = {
                "n_human": n_h,
                "n_ai": n_a,
                "zero_shot": _safe_auroc_ci(dy, pa_sz[dm], dg, n_boot=n_boot, seed=seed),
                "distilroberta_v1_clean": _safe_auroc_ci(dy, pa_st[dm], dg, n_boot=n_boot, seed=seed),
                "diff_roberta_minus_zeroshot": _safe_auroc_diff_ci(dy, pa_sz[dm], pa_st[dm], dg, n_boot=n_boot, seed=seed),
            }
        else:
            per_domain[dom] = {
                "n_human": n_h,
                "n_ai": n_a,
                "zero_shot": None,
                "distilroberta_v1_clean": None,
                "note": "single_class_ai_only",
            }

    return {
        "confound_note": (
            "Human paraphrase rows exist only in abstracts and reviews while AI spans 6 domains; "
            "unadjusted 6-domain pooled AUROC is omitted per AD-16 spec Decision 3A."
        ),
        "domain_matched_abstracts_reviews": {
            "n_human": int((m_y == 0).sum()),
            "n_ai": int((m_y == 1).sum()),
            "zero_shot": _safe_auroc_ci(m_y, m_sz, m_g, n_boot=n_boot, seed=seed),
            "distilroberta_v1_clean": _safe_auroc_ci(m_y, m_st, m_g, n_boot=n_boot, seed=seed),
            "diff_roberta_minus_zeroshot": _safe_auroc_diff_ci(m_y, m_sz, m_st, m_g, n_boot=n_boot, seed=seed),
        },
        "per_domain": per_domain,
    }


def run_ablations(
    cal_df: pd.DataFrame,
    raid_df: pd.DataFrame,
    zs_df: pd.DataFrame,
    rob_df: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    scale: str,
    zs_stat: str = "binoculars",
    zs_meta: dict | None = None,
    rob_meta: dict | None = None,
    ood_emb_meta: dict | None = None,
    finetuned_embeddings: np.ndarray | None = None,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict:
    """Freeze all calibration params on cal (>=150w) / val_cal and run all AD-39 ablations on locked splits."""
    all_ids = cal_df["id"].tolist() + raid_df["id"].tolist()
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(all_ids)}

    zs_idx = zs_df.set_index("id")
    rob_idx = rob_df.set_index("id")

    def _scores_for(sub: pd.DataFrame, stat: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids = sub["id"].tolist()
        sz = zs_idx.loc[ids, stat].to_numpy(dtype=np.float64)
        st = rob_idx.loc[ids, "logit_margin"].to_numpy(dtype=np.float64)
        emb = embeddings[[id_to_idx[i] for i in ids]]
        return sz, st, emb

    def _ft_emb_for(sub: pd.DataFrame) -> np.ndarray | None:
        if finetuned_embeddings is None:
            return None
        return finetuned_embeddings[[id_to_idx[i] for i in sub["id"].tolist()]]

    # Partition splits cleanly; filter `cal` strictly to >= 150 words per AD-16 spec Decision 2A.
    cal_human_all = cal_df[cal_df["split"] == "cal"].reset_index(drop=True)
    cal_human = cal_human_all[cal_human_all["word_count"] >= cal.MIN_WORDS_SUPPORTED].reset_index(drop=True)
    cal_counts_by_stratum = {
        str(k): int(v) for k, v in sorted(cal_human["stratum"].value_counts().items())
    }
    if len(cal_human_all) == 3000 and cal_counts_by_stratum != EXPECTED_V1_CAL_150PLUS_COUNTS:
        raise ValueError(
            f"unexpected v1 >=150w cal counts {cal_counts_by_stratum}; expected {EXPECTED_V1_CAL_150PLUS_COUNTS}"
        )

    ood_human = cal_df[cal_df["split"] == "locked_ood_test"].reset_index(drop=True)
    ood_150_mask = ood_human["word_count"].to_numpy() >= cal.MIN_WORDS_SUPPORTED
    ood_human_150 = ood_human.loc[ood_150_mask].reset_index(drop=True)

    val_all = raid_df[raid_df["split"] == "val_cal"].reset_index(drop=True)
    val_clean = val_all[val_all["attack"] == "none"].reset_index(drop=True)
    test_all = raid_df[raid_df["split"] == "test"].reset_index(drop=True)
    test_clean = test_all[test_all["attack"] == "none"].reset_index(drop=True)
    test_attacked = test_all[test_all["attack"] != "none"].reset_index(drop=True)
    para_test = raid_df[raid_df["split"] == "paraphrase_test"].reset_index(drop=True)

    # 1. Fit post-hoc temperature scaling strictly on val_cal clean.
    val_z_clean, val_t_clean, _ = _scores_for(val_clean, zs_stat)
    test_z_clean, test_t_clean, _ = _scores_for(test_clean, zs_stat)
    val_y_clean = val_clean["y"].to_numpy(dtype=np.int64)
    test_y_clean = test_clean["y"].to_numpy(dtype=np.int64)

    temp = cal.fit_temperature(val_t_clean, val_y_clean)
    temp_report = {
        "fit_split": "raid_expanded:val_cal(attack=none)",
        "fit_n": int(len(val_clean)),
        "temperature": round(temp, 5),
        "val_clean": {
            "auroc": round(fast_auroc(val_y_clean, val_t_clean), 4),
            "nll_before": round(cal.binary_nll(val_t_clean, val_y_clean, temperature=1.0), 4),
            "nll_after": round(cal.binary_nll(val_t_clean, val_y_clean, temperature=temp), 4),
            "ece_before": round(cal.expected_calibration_error(cal.scaled_probabilities(val_t_clean, 1.0), val_y_clean), 4),
            "ece_after": round(cal.expected_calibration_error(cal.scaled_probabilities(val_t_clean, temp), val_y_clean), 4),
        },
        "test_clean": {
            "auroc": round(fast_auroc(test_y_clean, test_t_clean), 4),
            "nll_before": round(cal.binary_nll(test_t_clean, test_y_clean, temperature=1.0), 4),
            "nll_after": round(cal.binary_nll(test_t_clean, test_y_clean, temperature=temp), 4),
            "ece_before": round(cal.expected_calibration_error(cal.scaled_probabilities(test_t_clean, 1.0), test_y_clean), 4),
            "ece_after": round(cal.expected_calibration_error(cal.scaled_probabilities(test_t_clean, temp), test_y_clean), 4),
        },
    }

    # 2. Fit 3-stratum Mondrian conformal calibrators & partial-Mahalanobis OOD strictly on `cal` (>= 150w).
    cal_sz, cal_st, cal_emb = _scores_for(cal_human, zs_stat)
    cal_strata = cal_human["stratum"].astype(str).tolist()
    cal_wcs = cal_human["word_count"].to_numpy(dtype=np.int64)

    calibrator_z = cal.MondrianConformalCalibrator.from_records(cal_sz, cal_strata, cal_wcs)
    calibrator_t = cal.MondrianConformalCalibrator.from_records(cal_st, cal_strata, cal_wcs)

    tc_ai_150_mask = (test_y_clean == 1) & (test_clean["word_count"].to_numpy() >= cal.MIN_WORDS_SUPPORTED)
    length_covariate_models = {
        "zero_shot": {
            st: {k: round(v, 5) for k, v in std.to_dict().items()}
            for st, std in sorted(calibrator_z.stratum_standardizers.items())
        },
        "distilroberta_v1_clean": {
            st: {k: round(v, 5) for k, v in std.to_dict().items()}
            for st, std in sorted(calibrator_t.stratum_standardizers.items())
        },
        "roberta_calibration_tail_diagnostic": {
            "cal_max_by_stratum": {
                st: {
                    "max_raw": round(float(calibrator_t.stratum_raw_scores[st][-1]), 4),
                    "max_standardized": round(float(calibrator_t.stratum_cov_scores[st][-1]), 4),
                }
                for st in sorted(calibrator_t.stratum_raw_scores)
            },
            "test_clean_ai_150plus_max_raw": (
                round(float(np.max(test_t_clean[tc_ai_150_mask])), 4) if int(tc_ai_150_mask.sum()) > 0 else None
            ),
        },
    }

    emb_by_stratum = {}
    grp_by_stratum = {}
    for st in cal.STRATA:
        m = cal_human["stratum"].to_numpy() == st
        emb_by_stratum[st] = cal_emb[m]
        grp_by_stratum[st] = cal_human.loc[m, "group_id"].astype(str).tolist()

    ood_partial = cal.PartialMahalanobisOOD.fit(
        emb_by_stratum,
        groups_by_stratum=grp_by_stratum,
        drop_top_k=5,
        n_components=64,
        quantile=0.99,
        n_folds=5,
        seed=SEED,
    )
    ood_full = cal.PartialMahalanobisOOD.fit(
        emb_by_stratum,
        groups_by_stratum=grp_by_stratum,
        drop_top_k=0,
        n_components=64,
        quantile=0.99,
        n_folds=5,
        seed=SEED,
    )

    # Pre-fetch locked split arrays for primary zero-shot stat.
    ood_sz, ood_st, ood_emb = _scores_for(ood_human, zs_stat)
    test_sz, test_st, test_emb = _scores_for(test_all, zs_stat)
    tc_sz, tc_st, tc_emb = _scores_for(test_clean, zs_stat)
    ta_sz, ta_st, ta_emb = _scores_for(test_attacked, zs_stat)
    pa_sz, pa_st, pa_emb = _scores_for(para_test, zs_stat)

    # Raw discrimination AUROCs with paired source_id-grouped bootstrap 95% CIs.
    tc_g = test_clean["source_id"].astype(str).to_numpy()
    tall_y = test_all["y"].to_numpy(dtype=np.int64)
    tall_g = test_all["source_id"].astype(str).to_numpy()
    ta_y = test_attacked["y"].to_numpy(dtype=np.int64)
    ta_g = test_attacked["source_id"].astype(str).to_numpy()

    raw_aurocs = {
        "zero_shot_stat": zs_stat,
        "test_clean": {
            "zero_shot": _safe_auroc_ci(test_y_clean, tc_sz, tc_g, n_boot=n_boot),
            "distilroberta_v1_clean": _safe_auroc_ci(test_y_clean, tc_st, tc_g, n_boot=n_boot),
            "diff_roberta_minus_zeroshot": _safe_auroc_diff_ci(test_y_clean, tc_sz, tc_st, tc_g, n_boot=n_boot),
            "zero_shot_all_primary_stats": {
                st_name: _safe_auroc_ci(
                    test_y_clean, _scores_for(test_clean, st_name)[0], tc_g, n_boot=n_boot
                )
                for st_name in zs.PRIMARY_STATS
            },
        },
        "test_all": {
            "zero_shot": _safe_auroc_ci(tall_y, test_sz, tall_g, n_boot=n_boot),
            "distilroberta_v1_clean": _safe_auroc_ci(tall_y, test_st, tall_g, n_boot=n_boot),
            "diff_roberta_minus_zeroshot": _safe_auroc_diff_ci(tall_y, test_sz, test_st, tall_g, n_boot=n_boot),
        },
        "test_non_paraphrase_attacks": {
            "zero_shot": _safe_auroc_ci(ta_y, ta_sz, ta_g, n_boot=n_boot),
            "distilroberta_v1_clean": _safe_auroc_ci(ta_y, ta_st, ta_g, n_boot=n_boot),
            "diff_roberta_minus_zeroshot": _safe_auroc_diff_ci(ta_y, ta_sz, ta_st, ta_g, n_boot=n_boot),
        },
        "paraphrase_test": _compute_paraphrase_raw_aurocs(para_test, pa_sz, pa_st, n_boot=n_boot),
    }

    default_cfg = cal.DecisionConfig()
    primary_mode: cal.ConformalMode = "stratum_covariate"

    # 3. Ablation 1: global_raw vs stratum_raw (Option 2B) vs stratum_covariate (Option 2A, v1 primary).
    ablation_granularity: dict[str, dict] = {}
    gran_tc_verdicts: dict[str, list[str]] = {}
    primary_ood_verdicts: list[str] = []
    primary_tc_verdicts: list[str] = []
    primary_ta_verdicts: list[str] = []
    primary_pa_verdicts: list[str] = []

    for mode in ("global_raw", "stratum_raw", "stratum_covariate"):
        _, v_ood = evaluate_cross_family_pipeline(
            ood_human, ood_sz, ood_st, calibrator_z, calibrator_t,
            mode=mode, config=default_cfg, ood_gate=ood_partial, embeddings=ood_emb,
        )
        _, v_tc = evaluate_cross_family_pipeline(
            test_clean, tc_sz, tc_st, calibrator_z, calibrator_t,
            mode=mode, config=default_cfg, ood_gate=ood_partial, embeddings=tc_emb,
        )
        s_ta, v_ta = evaluate_cross_family_pipeline(
            test_attacked, ta_sz, ta_st, calibrator_z, calibrator_t,
            mode=mode, config=default_cfg, ood_gate=ood_partial, embeddings=ta_emb,
        )
        _, v_pa = evaluate_cross_family_pipeline(
            para_test, pa_sz, pa_st, calibrator_z, calibrator_t,
            mode=mode, config=default_cfg, ood_gate=ood_partial, embeddings=pa_emb,
        )
        gran_tc_verdicts[mode] = v_tc
        if mode == primary_mode:
            primary_ood_verdicts = v_ood
            primary_tc_verdicts = v_tc
            primary_ta_verdicts = v_ta
            primary_pa_verdicts = v_pa
        ablation_granularity[mode] = {
            **_package_ood_summaries(ood_human, v_ood),
            "raid_test_clean": summarize_verdicts(test_clean, v_tc, n_boot=n_boot),
            "raid_test_clean_by_length_bin": _slice_eval_by_column(test_clean, v_tc, "length_bin"),
            "raid_test_non_paraphrase_attacks": s_ta,
            "raid_paraphrase_test": summarize_paraphrase_verdicts(para_test, v_pa, n_boot=n_boot),
        }

    ablation_granularity["paired_diffs_raid_test_clean_ai_recall_150plus"] = {
        "stratum_covariate_minus_stratum_raw": _paired_test_clean_recall_diff(
            test_clean, gran_tc_verdicts["stratum_raw"], gran_tc_verdicts["stratum_covariate"], n_boot=n_boot
        ),
        "stratum_covariate_minus_global_raw": _paired_test_clean_recall_diff(
            test_clean, gran_tc_verdicts["global_raw"], gran_tc_verdicts["stratum_covariate"], n_boot=n_boot
        ),
    }

    # 4. Ablation 2: Single-family vs Score Averaging vs Cross-Family Agreement (under primary_mode).
    avg_kit = build_score_average_baseline(cal_sz, cal_st, val_z_clean, val_t_clean, val_y_clean, temp)
    cal_zavg = cal.MondrianConformalCalibrator.from_records(
        avg_kit["z_avg_fn"](cal_sz, cal_st), cal_strata, cal_wcs
    )
    cal_pavg = cal.MondrianConformalCalibrator.from_records(
        avg_kit["prob_avg_fn"](cal_sz, cal_st), cal_strata, cal_wcs
    )

    ablation_combination: dict[str, dict] = {}
    single_tc_verdicts: dict[str, list[str]] = {}
    single_specs = [
        ("zero_shot_only_a005", calibrator_z, 0.005, lambda sz, st: sz),
        ("zero_shot_only_a010", calibrator_z, 0.010, lambda sz, st: sz),
        ("roberta_only_a005", calibrator_t, 0.005, lambda sz, st: st),
        ("roberta_only_a010", calibrator_t, 0.010, lambda sz, st: st),
        ("score_avg_zscore_a005", cal_zavg, 0.005, avg_kit["z_avg_fn"]),
        ("score_avg_zscore_a010", cal_zavg, 0.010, avg_kit["z_avg_fn"]),
        ("score_avg_prob_a005", cal_pavg, 0.005, avg_kit["prob_avg_fn"]),
        ("score_avg_prob_a010", cal_pavg, 0.010, avg_kit["prob_avg_fn"]),
    ]
    for label, c_obj, a_val, score_fn in single_specs:
        _, v_ood_s = evaluate_single_family_conformal(
            ood_human,
            score_fn(ood_sz, ood_st),
            c_obj,
            alpha=a_val,
            alpha_short=default_cfg.alpha_short,
            mode=primary_mode,
            length_gate=True,
            ood_gate=ood_partial,
            embeddings=ood_emb,
        )
        _, v_tc_s = evaluate_single_family_conformal(
            test_clean,
            score_fn(tc_sz, tc_st),
            c_obj,
            alpha=a_val,
            alpha_short=default_cfg.alpha_short,
            mode=primary_mode,
            length_gate=True,
            ood_gate=ood_partial,
            embeddings=tc_emb,
        )
        _, v_pa_s = evaluate_single_family_conformal(
            para_test,
            score_fn(pa_sz, pa_st),
            c_obj,
            alpha=a_val,
            alpha_short=default_cfg.alpha_short,
            mode=primary_mode,
            length_gate=True,
            ood_gate=ood_partial,
            embeddings=pa_emb,
        )
        single_tc_verdicts[label] = v_tc_s
        ablation_combination[label] = {
            **_package_ood_summaries(ood_human, v_ood_s),
            "raid_test_clean": summarize_verdicts(test_clean, v_tc_s, n_boot=n_boot),
            "raid_paraphrase_test": summarize_paraphrase_verdicts(para_test, v_pa_s, n_boot=n_boot),
        }

    cross_tc_verdicts: dict[str, list[str]] = {}
    for alt_stat in ("binoculars", "fast_detect_pair", "fast_detect_inst", "lastde_inst"):
        alt_cal_sz, _, _ = _scores_for(cal_human, alt_stat)
        alt_cal_z = cal.MondrianConformalCalibrator.from_records(alt_cal_sz, cal_strata, cal_wcs)
        a_ood_sz, _, _ = _scores_for(ood_human, alt_stat)
        a_tc_sz, _, _ = _scores_for(test_clean, alt_stat)
        a_pa_sz, _, _ = _scores_for(para_test, alt_stat)

        _, v_o = evaluate_cross_family_pipeline(
            ood_human, a_ood_sz, ood_st, alt_cal_z, calibrator_t,
            mode=primary_mode, config=default_cfg, ood_gate=ood_partial, embeddings=ood_emb,
        )
        _, v_tc = evaluate_cross_family_pipeline(
            test_clean, a_tc_sz, tc_st, alt_cal_z, calibrator_t,
            mode=primary_mode, config=default_cfg, ood_gate=ood_partial, embeddings=tc_emb,
        )
        _, v_pa = evaluate_cross_family_pipeline(
            para_test, a_pa_sz, pa_st, alt_cal_z, calibrator_t,
            mode=primary_mode, config=default_cfg, ood_gate=ood_partial, embeddings=pa_emb,
        )
        key = f"cross_family_{alt_stat}_and_roberta"
        cross_tc_verdicts[alt_stat] = v_tc
        ablation_combination[key] = {
            **_package_ood_summaries(ood_human, v_o),
            "raid_test_clean": summarize_verdicts(test_clean, v_tc, n_boot=n_boot),
            "raid_paraphrase_test": summarize_paraphrase_verdicts(para_test, v_pa, n_boot=n_boot),
        }

    base_cross_tc = cross_tc_verdicts.get(zs_stat, primary_tc_verdicts)
    ablation_combination["paired_diffs_raid_test_clean_ai_recall_150plus"] = {
        "fast_detect_pair_minus_binoculars": _paired_test_clean_recall_diff(
            test_clean, cross_tc_verdicts["binoculars"], cross_tc_verdicts["fast_detect_pair"], n_boot=n_boot
        ),
        "fast_detect_inst_minus_binoculars": _paired_test_clean_recall_diff(
            test_clean, cross_tc_verdicts["binoculars"], cross_tc_verdicts["fast_detect_inst"], n_boot=n_boot
        ),
        "lastde_inst_minus_binoculars": _paired_test_clean_recall_diff(
            test_clean, cross_tc_verdicts["binoculars"], cross_tc_verdicts["lastde_inst"], n_boot=n_boot
        ),
        "cross_family_minus_zero_shot_only_a005": _paired_test_clean_recall_diff(
            test_clean, single_tc_verdicts["zero_shot_only_a005"], base_cross_tc, n_boot=n_boot
        ),
        "cross_family_minus_roberta_only_a005": _paired_test_clean_recall_diff(
            test_clean, single_tc_verdicts["roberta_only_a005"], base_cross_tc, n_boot=n_boot
        ),
        "cross_family_minus_score_avg_prob_a005": _paired_test_clean_recall_diff(
            test_clean, single_tc_verdicts["score_avg_prob_a005"], base_cross_tc, n_boot=n_boot
        ),
    }

    # 5. Ablation 3: Word-count bins (< 150, 150-299, 300+) with vs without length gating.
    s_ood_nogate, v_ood_nogate = evaluate_cross_family_pipeline(
        ood_human, ood_sz, ood_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=ood_partial, embeddings=ood_emb,
        apply_length_gate=False,
    )
    s_tc_nogate, v_tc_nogate = evaluate_cross_family_pipeline(
        test_clean, tc_sz, tc_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=ood_partial, embeddings=tc_emb,
        apply_length_gate=False,
    )
    _, v_pa_nogate = evaluate_cross_family_pipeline(
        para_test, pa_sz, pa_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=ood_partial, embeddings=pa_emb,
        apply_length_gate=False,
    )

    para_matched_mask = para_test["domain"].isin(PARAPHRASE_MATCHED_DOMAINS).to_numpy()
    para_matched_df = para_test.loc[para_matched_mask].reset_index(drop=True)
    ablation_length_bins = {
        "with_length_gate": {
            "locked_ood_test_by_length_bin": _slice_eval_by_column(ood_human, primary_ood_verdicts, "length_bin"),
            "raid_test_clean_by_length_bin": _slice_eval_by_column(test_clean, primary_tc_verdicts, "length_bin"),
            "raid_paraphrase_domain_matched_by_length_bin": _slice_eval_by_column(
                para_matched_df, np.asarray(primary_pa_verdicts)[para_matched_mask].tolist(), "length_bin"
            ),
        },
        "without_length_gate": {
            "locked_ood_test_all_overall": s_ood_nogate,
            "locked_ood_test_by_length_bin": _slice_eval_by_column(ood_human, v_ood_nogate, "length_bin"),
            "raid_test_clean_overall": s_tc_nogate,
            "raid_test_clean_by_length_bin": _slice_eval_by_column(test_clean, v_tc_nogate, "length_bin"),
            "raid_paraphrase_domain_matched_by_length_bin": _slice_eval_by_column(
                para_matched_df, np.asarray(v_pa_nogate)[para_matched_mask].tolist(), "length_bin"
            ),
        },
    }

    # 6. Ablation 4: Partial-Mahalanobis (frozen pretrained drop5 vs drop0 vs fine-tuned drop5 vs no OOD).
    def _class_ood_flag_rates(gate_obj: cal.PartialMahalanobisOOD, sub_df: pd.DataFrame, sub_emb: np.ndarray) -> dict:
        m150 = sub_df["word_count"].to_numpy() >= cal.MIN_WORDS_SUPPORTED
        df150 = sub_df.loc[m150].reset_index(drop=True)
        e150 = sub_emb[m150]
        flags = np.array(
            [gate_obj.is_ood(e150[i], str(df150.loc[i, "stratum"]))[0] for i in range(len(df150))],
            dtype=bool,
        )
        y150 = df150["y"].to_numpy()
        ai_by_domain = {}
        for dom in sorted(df150["domain"].astype(str).unique()):
            dm = (df150["domain"].astype(str).to_numpy() == dom) & (y150 == 1)
            if int(dm.sum()) > 0:
                ai_by_domain[dom] = _rate_with_cp95(int((flags & dm).sum()), int(dm.sum()))
        return {
            "human_150plus": _rate_with_cp95(int((flags & (y150 == 0)).sum()), int((y150 == 0).sum())),
            "ai_150plus": _rate_with_cp95(int((flags & (y150 == 1)).sum()), int((y150 == 1).sum())),
            "ai_150plus_by_domain": ai_by_domain,
        }

    ood_cross_matrix = {}
    ood_150_emb = ood_emb[ood_150_mask]
    gate_specs: list[tuple[str, cal.PartialMahalanobisOOD, np.ndarray, np.ndarray]] = [
        ("pretrained_partial_drop5", ood_partial, ood_150_emb, tc_emb),
        ("pretrained_full_drop0", ood_full, ood_150_emb, tc_emb),
    ]

    ood_finetuned_partial: cal.PartialMahalanobisOOD | None = None
    ft_ood_emb = _ft_emb_for(ood_human)
    ft_tc_emb = _ft_emb_for(test_clean)
    if finetuned_embeddings is not None and ft_ood_emb is not None and ft_tc_emb is not None:
        ft_cal_emb = _ft_emb_for(cal_human)
        assert ft_cal_emb is not None
        ft_emb_by_st = {
            st: ft_cal_emb[cal_human["stratum"].to_numpy() == st] for st in cal.STRATA
        }
        ood_finetuned_partial = cal.PartialMahalanobisOOD.fit(
            ft_emb_by_st,
            groups_by_stratum=grp_by_stratum,
            drop_top_k=5,
            n_components=64,
            quantile=0.99,
            n_folds=5,
            seed=SEED,
        )
        gate_specs.append(("finetuned_partial_drop5", ood_finetuned_partial, ft_ood_emb[ood_150_mask], ft_tc_emb))

    for gate_name, gate_obj, src_ood_150_emb, src_tc_emb in gate_specs:
        mat_150 = {}
        for src_st in cal.STRATA:
            m = ood_human_150["stratum"].to_numpy() == src_st
            src_emb = src_ood_150_emb[m]
            row_rates = {}
            for tgt_st in cal.STRATA:
                dists = gate_obj.distances_batch(src_emb, tgt_st)
                thr = gate_obj.models[tgt_st].threshold
                k = int((dists > thr).sum())
                row_rates[tgt_st] = _rate_with_cp95(k, len(dists))
            mat_150[src_st] = row_rates
        ood_cross_matrix[gate_name] = {
            "thresholds": {st: round(gate_obj.models[st].threshold, 4) for st in cal.STRATA},
            "oof_exceed_rate": {st: round(gate_obj.models[st].oof_exceed_rate, 4) for st in cal.STRATA},
            "locked_ood_150plus_flag_rate_matrix_source_vs_target_stratum": mat_150,
            "raid_test_clean_150plus_ood_flag_rate_by_class": _class_ood_flag_rates(gate_obj, test_clean, src_tc_emb),
        }

    _, v_ood_full = evaluate_cross_family_pipeline(
        ood_human, ood_sz, ood_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=ood_full, embeddings=ood_emb,
    )
    _, v_tc_full = evaluate_cross_family_pipeline(
        test_clean, tc_sz, tc_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=ood_full, embeddings=tc_emb,
    )
    _, v_ood_nood = evaluate_cross_family_pipeline(
        ood_human, ood_sz, ood_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=None, embeddings=None,
    )
    _, v_tc_nood = evaluate_cross_family_pipeline(
        test_clean, tc_sz, tc_st, calibrator_z, calibrator_t,
        mode=primary_mode, config=default_cfg, ood_gate=None, embeddings=None,
    )
    ablation_ood_gate: dict[str, dict] = {
        "with_ood_gate_pretrained_partial_drop5": {
            **_package_ood_summaries(ood_human, primary_ood_verdicts),
            "raid_test_clean": summarize_verdicts(test_clean, primary_tc_verdicts, n_boot=n_boot),
        },
        "with_ood_gate_pretrained_full_drop0": {
            **_package_ood_summaries(ood_human, v_ood_full),
            "raid_test_clean": summarize_verdicts(test_clean, v_tc_full, n_boot=n_boot),
        },
        "no_ood_gate": {
            **_package_ood_summaries(ood_human, v_ood_nood),
            "raid_test_clean": summarize_verdicts(test_clean, v_tc_nood, n_boot=n_boot),
        },
        "mahalanobis_comparison": ood_cross_matrix,
    }
    if ood_finetuned_partial is not None and ft_ood_emb is not None and ft_tc_emb is not None:
        _, v_ood_ft = evaluate_cross_family_pipeline(
            ood_human, ood_sz, ood_st, calibrator_z, calibrator_t,
            mode=primary_mode, config=default_cfg, ood_gate=ood_finetuned_partial, embeddings=ft_ood_emb,
        )
        _, v_tc_ft = evaluate_cross_family_pipeline(
            test_clean, tc_sz, tc_st, calibrator_z, calibrator_t,
            mode=primary_mode, config=default_cfg, ood_gate=ood_finetuned_partial, embeddings=ft_tc_emb,
        )
        ablation_ood_gate["with_ood_gate_finetuned_partial_drop5"] = {
            **_package_ood_summaries(ood_human, v_ood_ft),
            "raid_test_clean": summarize_verdicts(test_clean, v_tc_ft, n_boot=n_boot),
        }

    # 7. Ablation 5: Sub-domain stylistic diagnostic + ELLIPSE proficiency band + attack breakdown.
    primary_ood_150_verdicts = np.asarray(primary_ood_verdicts)[ood_150_mask].tolist()
    ellipse_proficiency_diag: dict[str, dict] = {}
    if "proficiency_overall" in ood_human_150.columns:
        ell_mask = (
            (ood_human_150["stratum"].to_numpy() == "student_l2")
            & ood_human_150["proficiency_overall"].notna().to_numpy()
        )
        if int(ell_mask.sum()) > 0:
            ell_df = ood_human_150.loc[ell_mask].copy().reset_index(drop=True)
            ell_df["proficiency_band"] = [
                ellipse_proficiency_band(float(x)) for x in ell_df["proficiency_overall"].tolist()
            ]
            ell_v = np.asarray(primary_ood_150_verdicts)[ell_mask].tolist()
            ellipse_proficiency_diag = _slice_eval_by_column(ell_df, ell_v, "proficiency_band")

    subdomain_diagnostic = {
        "locked_ood_test_150plus_by_domain": _slice_eval_by_column(ood_human_150, primary_ood_150_verdicts, "domain"),
        "locked_ood_test_all_by_domain": _slice_eval_by_column(ood_human, primary_ood_verdicts, "domain"),
        "locked_ood_test_150plus_ellipse_by_proficiency_band": ellipse_proficiency_diag,
        "raid_test_clean_by_domain": _slice_eval_by_column(test_clean, primary_tc_verdicts, "domain"),
        "raid_test_attacked_by_attack": _slice_eval_by_column(test_attacked, primary_ta_verdicts, "attack"),
    }

    return {
        "ticket": "AD-16+AD-39",
        "spec_path": "docs/ad16_calibration_spec.md",
        "seed": SEED,
        "n_boot": int(n_boot),
        "zero_shot_scale": scale,
        "primary_zero_shot_stat": zs_stat,
        "primary_conformal_mode": primary_mode,
        "v1_fpr_target": 0.01,
        "hygiene_applied": True,
        "roberta_collapse_newlines": True,
        "ai_cliche_in_decision_rules": False,
        "p_e_enabled_in_v1": False,
        "decision_config": {
            "min_words": default_cfg.min_words,
            "long_text_words": default_cfg.long_text_words,
            "alpha_ai": default_cfg.alpha_ai,
            "alpha_short": default_cfg.alpha_short,
            "alpha_edit": default_cfg.alpha_edit,
            "alpha_edit_support": default_cfg.alpha_edit_support,
            "alpha_no_signal": default_cfg.alpha_no_signal,
        },
        "models": {
            "zero_shot": zs_meta or {"scale": scale, "pair": list(MODEL_PAIRS[scale])},
            "trained_transformer": rob_meta or {"base_model": ROBERTA_BASE, "collapse_newlines": True},
            "ood_embedding_encoder": ood_emb_meta or {"base_model": ROBERTA_BASE, "frozen_pretrained": True},
        },
        "splits": {
            "calibration_pool_cal_all_n": int(len(cal_human_all)),
            "calibration_pool_cal_150plus_n": int(len(cal_human)),
            "calibration_pool_cal_150plus_by_stratum": cal_counts_by_stratum,
            "calibration_pool_locked_ood_all_n": int(len(ood_human)),
            "calibration_pool_locked_ood_150plus_n": int(len(ood_human_150)),
            "calibration_pool_locked_ood_150plus_by_stratum": {
                str(k): int(v) for k, v in sorted(ood_human_150["stratum"].value_counts().items())
            },
            "raid_train_clean_n": int(len(raid_df[(raid_df["split"] == "train") & (raid_df["attack"] == "none")])),
            "raid_val_cal_clean_n": int(len(val_clean)),
            "raid_test_clean_n": int(len(test_clean)),
            "raid_test_attacked_n": int(len(test_attacked)),
            "raid_paraphrase_test_n": int(len(para_test)),
            "raid_paraphrase_domain_matched_n": int(para_matched_mask.sum()),
        },
        "temperature_scaling": temp_report,
        "length_covariate_models": length_covariate_models,
        "raw_family_aurocs": raw_aurocs,
        "ablation_1_conformal_granularity": ablation_granularity,
        "ablation_2_combination_and_families": ablation_combination,
        "ablation_3_length_bins": ablation_length_bins,
        "ablation_4_ood_gate": ablation_ood_gate,
        "ablation_5_subdomain_diagnostic": subdomain_diagnostic,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AD-16 & AD-39 v1 calibration pipeline and ablations")
    parser.add_argument("--scale", default="0.5b", choices=list(MODEL_PAIRS))
    parser.add_argument("--zs-stat", default="binoculars", choices=list(zs.PRIMARY_STATS))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    args = parser.parse_args()

    cal_df, raid_df = load_v1_datasets()
    all_ids = cal_df["id"].tolist() + raid_df["id"].tolist()
    all_texts = cal_df["clean_text"].tolist() + raid_df["clean_text"].tolist()

    zs_df, zs_elapsed, zs_dtype = score_or_load_v1_zeroshot(
        args.scale,
        all_ids,
        all_texts,
        batch_size=args.batch_size,
        max_length=args.max_length,
        checkpoint_every=args.checkpoint_every,
    )

    train_clean = raid_df[(raid_df["split"] == "train") & (raid_df["attack"] == "none")].reset_index(drop=True)
    rob_df, finetuned_embeddings, rob_meta = train_or_load_v1_roberta(train_clean, all_ids, all_texts)
    pretrained_embeddings, ood_emb_meta = extract_or_load_pretrained_roberta_embeddings(all_ids, all_texts)

    report = run_ablations(
        cal_df,
        raid_df,
        zs_df,
        rob_df,
        pretrained_embeddings,
        scale=args.scale,
        zs_stat=args.zs_stat,
        zs_meta={
            "scale": args.scale,
            "pair": list(MODEL_PAIRS[args.scale]),
            "dtype": zs_dtype,
            "elapsed_seconds": zs_elapsed,
        },
        rob_meta=rob_meta,
        ood_emb_meta=ood_emb_meta,
        finetuned_embeddings=finetuned_embeddings,
        n_boot=args.n_boot,
    )
    rendered = json.dumps(report, indent=2, allow_nan=False)
    _write_text_atomic(rendered + "\n", RESULTS_OUT)

    prim = report["ablation_1_conformal_granularity"]["stratum_covariate"]
    print("\n=== AD-16 / AD-39 Summary (stratum_covariate cross-family) ===")
    print("Temperature scaling:", json.dumps(report["temperature_scaling"], indent=2))
    print("Raw AUROCs:", json.dumps(report["raw_family_aurocs"], indent=2))
    print("Locked OOD >=150w by stratum:", json.dumps(prim["locked_ood_test_150plus_by_stratum"], indent=2))
    print("RAID test clean:", json.dumps(prim["raid_test_clean"], indent=2))
    print("RAID paraphrase (matched):", json.dumps(prim["raid_paraphrase_test"]["domain_matched_abstracts_reviews"], indent=2))


if __name__ == "__main__":
    main()
