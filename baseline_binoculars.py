"""Baseline 2: Binoculars (Hans et al., 2024), zero-shot, no training.

score = log-perplexity of the text under the performer model
        / cross-perplexity (how surprised the performer is by the observer's next-token guesses).
Low score -> AI. The paper uses Falcon-7B / Falcon-7B-instruct; we use the Qwen2.5-0.5B pair
(same tokenizer) so it runs on a laptop. Expect it to be weaker than the published numbers.

Same split and threshold rule as baseline_ppl.py so the results compare directly.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline_ppl import DEVICE, ROOT, SEED, threshold_at_fpr

OBSERVER, PERFORMER = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"


@torch.no_grad()
def binoculars(text, tok, obs, perf):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEVICE)
    lo, lp = obs(ids).logits[0, :-1].float(), perf(ids).logits[0, :-1].float()
    target = ids[0, 1:]
    log_ppl = torch.nn.functional.cross_entropy(lp, target)
    x_ppl = -(lo.softmax(-1) * lp.log_softmax(-1)).sum(-1).mean()
    return float(log_ppl / x_ppl)


def main():
    df = pd.read_json(ROOT / "data" / "raid_sample.jsonl", lines=True)
    df = df[df.generation.str.split().str.len() >= 50].reset_index(drop=True)
    df["y"] = (df.model != "human").astype(int)

    cache = ROOT / "data" / "binoculars_scores.parquet"
    if cache.exists() and len(pd.read_parquet(cache)) == len(df):
        df["score"] = pd.read_parquet(cache)["score"]
    else:
        tok = AutoTokenizer.from_pretrained(OBSERVER)
        obs = AutoModelForCausalLM.from_pretrained(OBSERVER).to(DEVICE).eval()
        perf = AutoModelForCausalLM.from_pretrained(PERFORMER).to(DEVICE).eval()
        scores = []
        for i, t in enumerate(df.generation):
            scores.append(binoculars(t, tok, obs, perf))
            if i % 200 == 0:
                print(f"{i}/{len(df)}")
        df["score"] = scores
        df[["score"]].to_parquet(cache)

    df["ai_score"] = -df.score  # flip so higher = more likely AI, like the other baselines
    clean, para = df[df.attack == "none"], df[df.attack == "paraphrase"]
    _, test = train_test_split(clean, test_size=0.3, stratify=clean.y.astype(str) + clean.domain, random_state=SEED)

    thr, tpr, fpr = threshold_at_fpr(test.y, test.ai_score)
    p_ai, p_h = para[para.y == 1].ai_score, para[para.y == 0].ai_score
    res = {
        "models": [OBSERVER, PERFORMER], "n_test": len(test), "n_paraphrase": len(para),
        "clean_auroc": roc_auc_score(test.y, test.ai_score),
        "clean_tpr_at_1pct_fpr": tpr, "clean_fpr_at_threshold": fpr,
        "paraphrase_auroc": roc_auc_score(para.y, para.ai_score),
        "paraphrase_ai_recall_at_threshold": float((p_ai >= thr).mean()),
        "paraphrase_human_fpr_at_threshold": float((p_h >= thr).mean()),
        "clean_auroc_by_domain": {d: roc_auc_score(g.y, g.ai_score) for d, g in test.groupby("domain")},
        "clean_auroc_by_model": {m: roc_auc_score(np.r_[np.zeros((test.y == 0).sum()), np.ones(len(g))],
                                                  np.r_[test[test.y == 0].ai_score, g.ai_score])
                                 for m, g in test[test.y == 1].groupby("model")},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "baseline_binoculars.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
