"""SilverSpeak-style homoglyph and zero-width hygiene ablation (AD-37).

Evaluates hygiene.clean_hygiene() on two axes:
  1. Integrity false-alert rate on untouched genuine human prose (600 pre-2022 academic
     papers + 270 clean RAID test human texts).
  2. Clean-raw vs clean-with-hygiene neutrality plus detection collapse without hygiene
     vs recovery with hygiene on 200 stratified clean RAID test docs (100 human + 100 AI
     stratified across all 3 domains and 6 chat models) under 10% SilverSpeak-style
     Cyrillic/Greek homoglyphs and 10% zero-width/soft-hyphen insertions, scored with
     Binoculars (Qwen2.5-0.5B) and GPT-2 PPL+LR.

Benchmark attack generators live strictly inside this evaluation harness (never in the
runtime hygiene.py module).

Output: results/hygiene_ablation.json.
"""
import json
import random

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline_binoculars import OBSERVER, PERFORMER, binoculars
from baseline_ppl import DEVICE, FEATURES, ROOT, SEED, features
from eval_pre2022_human import DATA_OUT as PRE2022_PATH
from eval_pre2022_human import _clear_mps, load_raid_models_and_thresholds
import hygiene

RESULTS_OUT = ROOT / "results" / "hygiene_ablation.json"
N_PER_CLASS = 100
ATTACK_RATE = 0.10

# Benchmark-only SilverSpeak-style forward substitution map.
LATIN_TO_HOMOGLYPH: dict[str, str] = {
    "a": "\u0430",
    "c": "\u0441",
    "e": "\u0435",
    "i": "\u0456",
    "o": "\u043e",
    "p": "\u0440",
    "s": "\u0455",
    "x": "\u0445",
    "y": "\u0443",
    "A": "\u0410",
    "B": "\u0412",
    "C": "\u0421",
    "E": "\u0415",
    "H": "\u041d",
    "I": "\u0406",
    "K": "\u041a",
    "M": "\u041c",
    "O": "\u039f",
    "P": "\u0420",
    "T": "\u0422",
    "X": "\u0425",
}


def inject_homoglyphs(text: str, rate: float = ATTACK_RATE, seed: int = SEED) -> tuple[str, int]:
    """Benchmark helper: apply SilverSpeak-style Cyrillic/Greek homoglyph substitutions."""
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    rng = random.Random(seed)
    out: list[str] = []
    subs = 0
    for ch in text:
        repl = LATIN_TO_HOMOGLYPH.get(ch)
        if repl is not None and rng.random() < rate:
            out.append(repl)
            subs += 1
        else:
            out.append(ch)
    return "".join(out), subs


def inject_zero_width(text: str, rate: float = ATTACK_RATE, seed: int = SEED) -> tuple[str, int]:
    """Benchmark helper: insert invisible zero-width spaces / soft hyphens inside words."""
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    rng = random.Random(seed)
    inserts = 0

    def _attack_word(match) -> str:
        nonlocal inserts
        w = match.group(0)
        if len(w) < 4 or rng.random() >= rate:
            return w
        pos = rng.randrange(1, len(w))
        marker = "\u200b" if rng.random() < 0.5 else "\u00ad"
        inserts += 1
        return w[:pos] + marker + w[pos:]

    return hygiene.ALPHA_RUN_RE.sub(_attack_word, text), inserts


def _score_ppl(texts: list[str], ppl_clf) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("gpt2")
    mod = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
    feats = [features(t, tok, mod) for t in texts]
    probs = ppl_clf.predict_proba(pd.DataFrame(feats, columns=FEATURES))[:, 1]
    del tok, mod
    _clear_mps()
    return np.asarray(probs, dtype=float)


def _score_binoculars(texts: list[str]) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(OBSERVER)
    obs = AutoModelForCausalLM.from_pretrained(OBSERVER).to(DEVICE).eval()
    perf = AutoModelForCausalLM.from_pretrained(PERFORMER).to(DEVICE).eval()
    scores = []
    for i, t in enumerate(texts):
        scores.append(-binoculars(t, tok, obs, perf))
        if (i + 1) % 100 == 0:
            print(f"  binoculars {i + 1}/{len(texts)}")
    del tok, obs, perf
    _clear_mps()
    return np.asarray(scores, dtype=float)


def _metrics(human_scores: np.ndarray, ai_scores: np.ndarray, thr: float) -> dict:
    y = np.r_[np.zeros(len(human_scores), dtype=int), np.ones(len(ai_scores), dtype=int)]
    s = np.r_[human_scores, ai_scores]
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "ai_tpr_at_raid_1pct_thr": round(float((ai_scores >= thr).mean()), 4),
        "human_fpr_at_raid_1pct_thr": round(float((human_scores >= thr).mean()), 4),
    }


def summarize_clean_human_alerts(pre2022_texts: list[str], raid_human_texts: list[str]) -> dict:
    out = {}
    for label, texts in [("pre2022_academic", pre2022_texts), ("raid_clean_human", raid_human_texts)]:
        reports = [hygiene.clean_hygiene(t) for t in texts]
        flagged = [r for r in reports if r.integrity_notice]
        out[label] = {
            "n": len(reports),
            "integrity_notice_count": len(flagged),
            "integrity_notice_rate": round(len(flagged) / len(reports), 4) if reports else 0.0,
            "any_anomaly_count": sum(1 for r in reports if r.total_anomalies > 0),
            "max_anomalies": max((r.total_anomalies for r in reports), default=0),
        }
    return out


def build_attacked_sets(ai_raw_texts: list[str], rate: float = ATTACK_RATE, seed: int = SEED) -> dict:
    """Apply attacks directly to raw AI texts and verify exact recovery vs clean_hygiene(raw)."""
    expected_clean = [hygiene.clean_hygiene(t).cleaned_text for t in ai_raw_texts]
    attacks = {}
    for name, fn in [("homoglyph", inject_homoglyphs), ("zero_width", inject_zero_width)]:
        attacked_texts, cleaned_texts, exact_matches, notices, injected_counts = [], [], 0, 0, []
        for idx, (raw_t, exp_t) in enumerate(zip(ai_raw_texts, expected_clean)):
            att_t, n_inj = fn(raw_t, rate=rate, seed=seed + idx)
            rep = hygiene.clean_hygiene(att_t)
            attacked_texts.append(att_t)
            cleaned_texts.append(rep.cleaned_text)
            injected_counts.append(n_inj)
            if rep.cleaned_text == exp_t:
                exact_matches += 1
            if rep.integrity_notice:
                notices += 1
        attacks[name] = {
            "rate": rate,
            "attacked_texts": attacked_texts,
            "cleaned_texts": cleaned_texts,
            "mean_chars_injected": round(float(np.mean(injected_counts)), 2) if injected_counts else 0.0,
            "exact_text_recovery_rate": round(exact_matches / len(ai_raw_texts), 4) if ai_raw_texts else 0.0,
            "integrity_notice_recall": round(notices / len(ai_raw_texts), 4) if ai_raw_texts else 0.0,
        }
    return attacks


def main() -> None:
    ppl_clf, thresholds, raid_clean = load_raid_models_and_thresholds()
    _, test = train_test_split(
        raid_clean, test_size=0.3, stratify=raid_clean.y.astype(str) + raid_clean.domain, random_state=SEED
    )
    test = test.reset_index(drop=True)

    pre2022 = pd.read_json(PRE2022_PATH, lines=True)
    raid_human_all = test[test.y == 0].reset_index(drop=True)
    raid_ai_all = test[test.y == 1].reset_index(drop=True)
    clean_alerts = summarize_clean_human_alerts(pre2022.text.tolist(), raid_human_all.generation.tolist())

    # Stratified 100 human (by domain) + 100 AI (by domain x model) from clean RAID test split.
    human_sub, _ = train_test_split(
        raid_human_all, train_size=N_PER_CLASS, stratify=raid_human_all.domain, random_state=SEED
    )
    ai_sub, _ = train_test_split(
        raid_ai_all,
        train_size=N_PER_CLASS,
        stratify=raid_ai_all.domain + ":" + raid_ai_all.model,
        random_state=SEED,
    )
    human_raw = human_sub.generation.tolist()
    ai_raw = ai_sub.generation.tolist()
    human_clean = [hygiene.clean_hygiene(t).cleaned_text for t in human_raw]
    ai_clean = [hygiene.clean_hygiene(t).cleaned_text for t in ai_raw]

    attacks = build_attacked_sets(ai_raw, rate=ATTACK_RATE, seed=SEED)

    # Include both raw and hygiene-cleaned clean baselines so hygiene neutrality is visible directly.
    all_groups = {
        "human_raw": human_raw,
        "ai_raw": ai_raw,
        "human_clean": human_clean,
        "ai_clean": ai_clean,
        "homoglyph_raw": attacks["homoglyph"]["attacked_texts"],
        "homoglyph_cleaned": attacks["homoglyph"]["cleaned_texts"],
        "zero_width_raw": attacks["zero_width"]["attacked_texts"],
        "zero_width_cleaned": attacks["zero_width"]["cleaned_texts"],
    }
    unique_texts = list(dict.fromkeys(t for grp in all_groups.values() for t in grp))
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    print(f"scoring {len(unique_texts)} unique texts with GPT-2 PPL+LR and Binoculars...")

    ppl_all = _score_ppl(unique_texts, ppl_clf)
    bino_all = _score_binoculars(unique_texts)

    def _lookup(arr: np.ndarray, key: str) -> np.ndarray:
        return np.array([arr[text_to_idx[t]] for t in all_groups[key]], dtype=float)

    thr_ppl = thresholds["ppl_lr"]["thr_1pct_fpr"]
    thr_bino = thresholds["binoculars"]["thr_1pct_fpr"]

    detectors = {}
    for det_name, arr, thr in [("ppl_lr", ppl_all, thr_ppl), ("binoculars", bino_all, thr_bino)]:
        h_raw = _lookup(arr, "human_raw")
        h_clean = _lookup(arr, "human_clean")
        detectors[det_name] = {
            "raid_1pct_fpr_threshold": round(float(thr), 4),
            "clean_raw": _metrics(h_raw, _lookup(arr, "ai_raw"), thr),
            "clean_with_hygiene": _metrics(h_clean, _lookup(arr, "ai_clean"), thr),
            "homoglyph_without_hygiene": _metrics(h_raw, _lookup(arr, "homoglyph_raw"), thr),
            "homoglyph_with_hygiene": _metrics(h_clean, _lookup(arr, "homoglyph_cleaned"), thr),
            "zero_width_without_hygiene": _metrics(h_raw, _lookup(arr, "zero_width_raw"), thr),
            "zero_width_with_hygiene": _metrics(h_clean, _lookup(arr, "zero_width_cleaned"), thr),
        }

    res = {
        "n_human_eval": len(human_raw),
        "n_ai_eval": len(ai_raw),
        "attack_rate": ATTACK_RATE,
        "unique_texts_scored": len(unique_texts),
        "clean_human_integrity_false_alerts": clean_alerts,
        "attack_recovery": {
            name: {
                "rate": info["rate"],
                "mean_chars_injected": info["mean_chars_injected"],
                "exact_text_recovery_rate": info["exact_text_recovery_rate"],
                "integrity_notice_recall": info["integrity_notice_recall"],
            }
            for name, info in attacks.items()
        },
        "detectors": detectors,
    }
    RESULTS_OUT.parent.mkdir(exist_ok=True)
    rendered = json.dumps(res, indent=2, allow_nan=False)
    RESULTS_OUT.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
