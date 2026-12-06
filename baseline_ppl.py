"""Baseline 1: perplexity / burstiness features from GPT-2 + logistic regression.

The textbook "GPTZero-style" detector. Turnitin's whitepaper (p. 8) says its model does NOT
work this way, which is why it's the first baseline.

Train on clean RAID (attack=none), then test on:
  - held-out clean text           -> AUROC, TPR at 1% FPR
  - paraphrased AI text           -> recall at the clean threshold
  - paraphrased human text        -> false positive rate at the clean threshold
Results go to results/baseline_ppl.json.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 13
ROOT = Path(__file__).parent
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
FEATURES = ["mean_nll", "std_nll", "burstiness", "mean_log_rank"]


def threshold_at_fpr(y, score, max_fpr=0.01):
    """Highest-recall threshold whose FPR stays <= max_fpr. Returns (threshold, tpr, fpr)."""
    fpr, tpr, thr = roc_curve(y, score)
    i = np.flatnonzero(fpr <= max_fpr)[-1]
    return thr[i], tpr[i], fpr[i]


@torch.no_grad()
def features(text, tok, model):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEVICE)
    logits = model(ids).logits[0, :-1].float()
    target = ids[0, 1:]
    nll = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    rank = (logits > logits.gather(1, target[:, None])).sum(1) + 1
    nll, rank = nll.cpu().numpy(), rank.cpu().numpy()

    # Burstiness: spread of per-sentence perplexity. Map tokens to sentences by character offset.
    offsets = tok(text, return_offsets_mapping=True, truncation=True, max_length=512)["offset_mapping"][1:]
    ends = [m.end() for m in re.finditer(r"[.!?]+\s|\n+", text)] + [len(text)]
    sent = np.searchsorted(ends, [s for s, _ in offsets], side="right")
    per_sent = [nll[sent == k].mean() for k in np.unique(sent) if (sent == k).sum() >= 3]
    burst = float(np.std(per_sent) / np.mean(per_sent)) if len(per_sent) > 1 else 0.0
    return [float(nll.mean()), float(nll.std()), burst, float(np.log(rank).mean())]


def main():
    df = pd.read_json(ROOT / "data" / "raid_sample.jsonl", lines=True)
    df = df[df.generation.str.split().str.len() >= 50].reset_index(drop=True)  # drop near-empty rows
    df["y"] = (df.model != "human").astype(int)

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
    cache = ROOT / "data" / "ppl_features.parquet"
    if cache.exists() and len(pd.read_parquet(cache)) == len(df):
        df[FEATURES] = pd.read_parquet(cache)[FEATURES]
    else:
        feats = []
        for i, t in enumerate(df.generation):
            feats.append(features(t, tok, model))
            if i % 200 == 0:
                print(f"{i}/{len(df)}")
        df[FEATURES] = feats
        df[FEATURES].to_parquet(cache)

    clean, para = df[df.attack == "none"], df[df.attack == "paraphrase"]
    train, test = train_test_split(clean, test_size=0.3, stratify=clean.y.astype(str) + clean.domain, random_state=SEED)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[FEATURES], train.y)

    s_test = clf.predict_proba(test[FEATURES])[:, 1]
    thr, tpr, fpr = threshold_at_fpr(test.y, s_test)
    s_para = clf.predict_proba(para[FEATURES])[:, 1]
    res = {
        "n_train": len(train), "n_test": len(test), "n_paraphrase": len(para),
        "clean_auroc": roc_auc_score(test.y, s_test),
        "clean_tpr_at_1pct_fpr": tpr, "clean_fpr_at_threshold": fpr,
        "paraphrase_auroc": roc_auc_score(para.y, s_para),
        "paraphrase_ai_recall_at_threshold": float((s_para[para.y == 1] >= thr).mean()),
        "paraphrase_human_fpr_at_threshold": float((s_para[para.y == 0] >= thr).mean()),
        "clean_auroc_by_domain": {d: roc_auc_score(g.y, s_test[test.domain == d]) for d, g in test.groupby("domain")},
        "coefficients": dict(zip(FEATURES, clf[-1].coef_[0].round(3).tolist())),
        "note": "1% FPR is estimated from ~270 human test texts, so it rests on 2-3 documents. Treat it as rough.",
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "baseline_ppl.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    # Self-check for the one piece of non-obvious logic.
    t, tp, fp = threshold_at_fpr(np.array([0] * 100 + [1] * 10), np.r_[np.linspace(0, 0.5, 100), np.linspace(0.6, 1, 10)])
    assert fp <= 0.01 and tp == 1.0, (t, tp, fp)
    main()
