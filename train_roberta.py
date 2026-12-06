"""Baseline 3: fine-tuned DistilRoBERTa classifier, the closest open stand-in for Turnitin's
documented design (a trained Transformer classifier, whitepaper p. 8).

Same split, threshold rule and test sets as baselines 1-2. Paraphrased rows whose source text
is in the training split are dropped, so the paraphrase test can't reward memorisation.
Writes models/distilroberta/, data/roberta_scores.parquet and results/roberta.json.
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_ppl import DEVICE, ROOT, SEED, threshold_at_fpr

BASE = "distilroberta-base"
MAX_LEN, BATCH, EPOCHS, LR = 256, 16, 3, 2e-5


def batches(texts, labels=None, shuffle=False, rng=None):
    idx = rng.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for i in range(0, len(idx), BATCH):
        j = idx[i:i + BATCH]
        yield [texts[k] for k in j], (None if labels is None else torch.tensor(labels[j]))


@torch.no_grad()
def score(texts, tok, model):
    model.eval()
    out = []
    for xb, _ in batches(texts):
        enc = tok(xb, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
        logits = model(**enc).logits.float()
        out += (logits[:, 1] - logits[:, 0]).cpu().tolist()  # AI-vs-human margin; higher = more AI
    return np.array(out)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    df = pd.read_json(ROOT / "data" / "raid_sample.jsonl", lines=True)
    df = df[df.generation.str.split().str.len() >= 50].reset_index(drop=True)
    df["y"] = (df.model != "human").astype(int)
    clean, para = df[df.attack == "none"], df[df.attack == "paraphrase"]
    train, test = train_test_split(clean, test_size=0.3, stratify=clean.y.astype(str) + clean.domain, random_state=SEED)
    leaked = para.source_id.isin(train.source_id)
    para = para[~leaked]

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    texts, labels = train.generation.tolist(), train.y.to_numpy()
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for xb, yb in batches(texts, labels, shuffle=True, rng=rng):
            enc = tok(xb, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
            loss = model(**enc, labels=yb.to(DEVICE)).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.4f}")
    model.save_pretrained(ROOT / "models" / "distilroberta")
    tok.save_pretrained(ROOT / "models" / "distilroberta")

    s_test, s_para = score(test.generation.tolist(), tok, model), score(para.generation.tolist(), tok, model)
    pd.concat([pd.DataFrame({"id": test.id, "set": "test", "score": s_test}),
               pd.DataFrame({"id": para.id, "set": "paraphrase", "score": s_para})]).to_parquet(ROOT / "data" / "roberta_scores.parquet")

    thr, tpr, fpr = threshold_at_fpr(test.y, s_test)
    py = para.y.to_numpy()
    h = test.y.to_numpy() == 0
    res = {
        "base_model": BASE, "max_len": MAX_LEN, "epochs": EPOCHS, "lr": LR,
        "n_train": len(train), "n_test": len(test), "n_paraphrase": len(para), "paraphrase_dropped_for_leakage": int(leaked.sum()),
        "clean_auroc": roc_auc_score(test.y, s_test),
        "clean_tpr_at_1pct_fpr": tpr, "clean_fpr_at_threshold": fpr,
        "paraphrase_auroc": roc_auc_score(py, s_para),
        "paraphrase_ai_recall_at_threshold": float((s_para[py == 1] >= thr).mean()),
        "paraphrase_human_fpr_at_threshold": float((s_para[py == 0] >= thr).mean()),
        "clean_auroc_by_model": {m: roc_auc_score(np.r_[np.zeros(h.sum()), np.ones(len(g))], np.r_[s_test[h], s_test[test.model.to_numpy() == m]])
                                 for m, g in test[test.y == 1].groupby("model")},
    }
    (ROOT / "results" / "roberta.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
