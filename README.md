# AI Detector Paper

An open-source research codebase for studying commercial AI-writing detection as a black box (starting from Turnitin's September 2026 whitepaper) and building an honest, low-false-positive open detector with a planned public web app.

## Ground rules

- **No probing or scraping commercial detectors.** Every Turnitin figure referenced in the accompanying paper comes from public documentation or peer-reviewed independent evaluations.
- **No evasion tools.** Watermark robustness and homoglyph/zero-width tests live strictly inside evaluation harnesses to test and harden the detector, never in runtime preprocessing or as standalone bypassers.
- **Evidence, never proof.** A universal 100% AI detector is impossible as model distributions approach human text (Sadasivan et al., 2023). The goal here is bounded low false positives (`<= 0.5% to 1%` per calibrated domain stratum) paired with explicit abstention (`Inconclusive`) when inputs are short, out of distribution, or disputed across model families.

## Empirical results so far

### 1. RAID baselines (2,406-row balanced sample, seed 13)

Three baseline detectors were evaluated on clean RAID (`abstracts`, `books`, `news`; 6 chat models; `n_test = 540`) and on paraphrased RAID texts. Numbers below match the committed `results/*.json` files directly: `baseline_ppl.py` and `baseline_binoculars.py` scored all `604` paraphrased rows, while `train_roberta.py` dropped `91` paraphrased rows whose `source_id` appeared in training (`n = 513`).

| Detector | Clean AUROC | Clean TPR at 1% FPR | Paraphrased n | Paraphrased AUROC | Paraphrased AI recall | AI-paraphrased human flagged |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 perplexity + LR (`baseline_ppl.py`) | 0.923 | 0.68 | 604 | 0.807 | 0.48 | 0.09 |
| Binoculars Qwen2.5-0.5B (`baseline_binoculars.py`) | 0.889 | 0.55 | 604 | **0.877** | 0.72 | 0.14 |
| DistilRoBERTa (`train_roberta.py`) | **0.998** | **0.99** | 513 | 0.845 | **0.80** | 0.25 |

*Caveats found during auditing:* Baseline 3's `0.998` clean AUROC is inflated by in-distribution evaluation, row-level `source_id` overlap in the clean split, test-set threshold fitting, and a formatting shortcut proved below. Fixing those splits with `GroupShuffleSplit(groups=source_id)` and a separate human calibration pool is part of v1.

### 2. Pre-2022 human academic OOD check and causal newline shortcut (`eval_pre2022_human.py`)

Evaluated all three baselines (at their clean-RAID 1% FPR thresholds) on **600 verified pre-November-2022 human academic texts** with zero overlap against RAID: 300 pre-2019 PubMedQA biomedical papers, 200 non-CS arXiv abstracts (2019 to 2021), and 100 CS arXiv abstracts (2019 to 2021).

| Detector | Overall OOD FPR (n=600) | PubMed biomed (n=300) | arXiv non-CS (n=200) | arXiv CS (n=100) |
|---|---:|---:|---:|---:|
| GPT-2 perplexity + LR | 11.3% (68) | 22.0% (66) | 0.0% (0) | 2.0% (2) |
| Binoculars (Qwen2.5-0.5B) | **1.5%** (9) | **1.3%** (4) | **1.5%** (3) | **2.0%** (2) |
| DistilRoBERTa (unwrapped prose) | 59.5% (357) | 23.3% (70) | 95.5% (191) | 96.0% (96) |
| DistilRoBERTa (same 600 texts, 78-col `\n` wrapped) | **0.0%** (0) | **0.0%** (0) | **0.0%** (0) | **0.0%** (0) |
| All 3 detectors unanimous | **0.33%** (2) | - | - | - |

- **Causal shortcut:** In clean RAID, `100%` of human `abstracts` carry hard 80-column `\n` line wraps (mean `15.5` newlines) compared to `29.4%` of AI abstracts (mean `1.57`), while `0%` of human `books` contain `\n` compared to `68.0%` of AI books. Wrapping the 600 pre-2022 human papers back to 78 columns flipped DistilRoBERTa's FPR from `59.5%` to `0.0%` (paired median logit shift `-12.77` overall, `-14.66` on CS arXiv). At the exact 5% clean-RAID operating point (`4.81%` clean FPR), DistilRoBERTa's unwrapped OOD FPR reached `79.2%` (`475/600`).
- **Low-perplexity clinical prose:** GPT-2 PPL+LR flagged `22.0%` of pre-2019 PubMed papers (`66` of `68` flagged docs overall); across all 600 pre-2022 papers, flagged texts had much lower token surprise (`mean_nll` `2.50` flagged vs `3.42` passed overall).
- **AI-cliché words in genuine pre-2022 writing:** `5.0%` of all pre-2022 human papers (`12.0%` of CS arXiv) already contain post-2022 excess-vocabulary terms like *crucial*, *leverage*, or *delve*. Hard keyword blacklists stay out of every detection rule.

### 3. Deterministic unicode hygiene and SilverSpeak ablation (`hygiene.py`, `eval_hygiene_ablation.py`)

`hygiene.clean_hygiene()` strips zero-width, soft-hyphen, bidi control, Unicode Tag (`U+E0000` to `U+E007F`), and blank filler characters; applies NFKC normalization (counting fullwidth alphanumerics and obfuscated Math/Letterlike/Roman words while folding ordinary PDF ligatures and preserving standalone STEM math variables); maps TR39 Cyrillic and Greek homoglyphs in mixed-script or all-homoglyph Latin-document tokens (preserving genuine Cyrillic words and standalone lowercase Greek STEM symbols); unwraps hard single-line breaks; and emits a separate integrity notice when `>= 3` anomalous characters or `>= 1` explicit bidi override/isolate controls are found.

- **Clean human false-alert rate:** `0 / 600` (`0.0%`) on pre-2022 academic papers and `0 / 270` (`0.0%`) on clean RAID human texts.
- **Ablation on 100 clean RAID human test docs (stratified by domain) vs 100 clean RAID AI test docs (stratified by domain x model), from `results/hygiene_ablation.json`:**

| Detector | Condition | AUROC | AI TPR at RAID 1% thr | Human FPR at RAID 1% thr | Exact text recovery | Integrity notice recall |
|---|---|---:|---:|---:|---:|---:|
| Binoculars (0.5B) | Clean raw | 0.8947 | 0.56 | 0.01 | - | - |
| Binoculars (0.5B) | Clean with hygiene | 0.8907 | 0.56 | 0.01 | - | - |
| Binoculars (0.5B) | 10% homoglyphs (no hygiene) | 0.4616 | 0.04 | 0.01 | - | - |
| Binoculars (0.5B) | 10% homoglyphs (with hygiene) | **0.8907** | **0.56** | **0.01** | 1.00 | 1.00 |
| Binoculars (0.5B) | 10% zero-width (no hygiene) | 0.6061 | 0.14 | 0.01 | - | - |
| Binoculars (0.5B) | 10% zero-width (with hygiene) | **0.8907** | **0.56** | **0.01** | 1.00 | 0.98 |
| GPT-2 PPL + LR | Clean raw | 0.9243 | 0.69 | 0.01 | - | - |
| GPT-2 PPL + LR | Clean with hygiene* | 0.8918 | 0.69 | 0.05 | - | - |
| GPT-2 PPL + LR | 10% homoglyphs (no hygiene) | 0.2137 | 0.00 | 0.01 | - | - |
| GPT-2 PPL + LR | 10% homoglyphs (with hygiene)* | **0.8918** | **0.69** | 0.05 | 1.00 | 1.00 |
| GPT-2 PPL + LR | 10% zero-width (no hygiene) | 0.4295 | 0.00 | 0.01 | - | - |
| GPT-2 PPL + LR | 10% zero-width (with hygiene)* | **0.8918** | **0.69** | 0.05 | 1.00 | 0.98 |

*\*Note on `ppl_lr` human FPR:* `baseline_ppl.py` was trained and thresholded on raw RAID text and treats `\n+` as sentence boundaries for burstiness, so unwrapping hard RAID `\n` line breaks raises its clean human FPR from `0.01` to `0.05` (while Binoculars stays at `0.01`). All v1 and v2 pipelines run `hygiene.clean_hygiene()` before training and calibration.

### 4. Zero-shot scaling, Fast-DetectGPT, and Lastde (`zeroshot.py`, `eval_zeroshot_scaling.py`)

Scored all `2,945` unique documents after `hygiene.clean_hygiene()` using `Qwen2.5-0.5B` and `Qwen2.5-1.5B` base/instruct pairs (fp16 on MPS; chunked fp32 logits, `use_cache=False`, atomic 200-doc checkpoints; `1.5b` finished in `2,146.0s`). Clean RAID is split 50/50 with `GroupShuffleSplit(groups=source_id, random_state=13)` into disjoint calibration (`n = 908`, `443` human) and locked test (`n = 889`, `457` human) sets with zero `source_id` overlap; `56` paraphrased rows sharing a calibration `source_id` are dropped (`n = 548` remaining). All `1%` and `5%` FPR thresholds are frozen on calibration only (`results/zeroshot_scaling.json`).

| Scale | Statistic | Clean AUROC | GPT-4 AUROC | Clean TPR @cal 1% | Test FPR @cal 1% | Paraphrase AUROC | Para AI recall | Pre-2022 OOD FPR (n=600) | OOD CP95 upper |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5b` | `binoculars` | 0.8530 | 0.7919 | **56.25%** | 0.66% | 0.8726 | 68.13% | 1.33% (8) | 2.39% |
| `0.5b` | `fast_detect_pair` | 0.8481 | 0.7881 | 49.07% | 0.66% | 0.8126 | 64.47% | 0.50% (3) | 1.29% |
| `0.5b` | `fast_detect_base` | 0.8299 | 0.7395 | 42.36% | 0.66% | 0.7965 | 60.44% | 0.50% (3) | 1.29% |
| `0.5b` | `fast_detect_inst` | 0.8501 | 0.7830 | 48.15% | 0.66% | 0.8094 | 60.07% | **0.33%** (2) | **1.05%** |
| `0.5b` | `lastde_inst` | 0.8870 | **0.8388** | 32.64% | 0.88% | 0.7513 | 2.93% | 3.17% (19) | 4.61% |
| `0.5b` | `lastde_plus` | 0.8505 | 0.7837 | 50.00% | 0.66% | 0.8178 | 62.64% | 0.50% (3) | 1.29% |
| `1.5b` | `binoculars` | 0.8464 | 0.8090 | 51.62% | 0.44% | **0.8827** | **72.16%** | 1.33% (8) | 2.39% |
| `1.5b` | `fast_detect_pair` | 0.8414 | 0.8084 | 42.13% | **0.22%** | 0.8220 | 64.84% | 0.50% (3) | 1.29% |
| `1.5b` | `fast_detect_base` | 0.8279 | 0.7665 | 42.82% | **0.22%** | 0.8048 | 65.20% | 0.67% (4) | 1.52% |
| `1.5b` | `fast_detect_inst` | 0.8128 | 0.7395 | 42.13% | **0.22%** | 0.7571 | 60.07% | 0.50% (3) | 1.29% |
| `1.5b` | `lastde_inst` | **0.8873** | 0.8187 | 32.87% | 0.44% | 0.7345 | 0.37% | 2.17% (13) | 3.42% |
| `1.5b` | `lastde_plus` | 0.8129 | 0.7402 | 40.51% | **0.22%** | 0.7680 | 60.81% | 0.50% (3) | 1.29% |

- **Cross-model pairs gain on GPT-4 and paraphrases at `1.5b`:** `binoculars` rises from `0.7919` to `0.8090` on GPT-4 and from `0.8726` to `0.8827` on paraphrased text (`68.13%` to `72.16%` AI recall, while AI-paraphrased human flagged falls from `10.18%` to `6.91%`, and `5%`-cal OOD FPR drops from `7.17%` to `3.83%`). `fast_detect_pair` gains similarly on GPT-4 (`0.7881` to `0.8084`) and paraphrases (`0.8126` to `0.8220`).
- **Overall clean AUROC dips slightly on older models:** `cohere-chat` (`0.9631` to `0.9434`) and `llama-chat` (`0.9038` to `0.8574`) drop for `1.5b` `binoculars`, while `chatgpt`, `gpt4`, and `mpt-chat` rise. White-box `fast_detect_inst` and `lastde_plus` also fall at `1.5b` (`0.8501` to `0.8128` and `0.8505` to `0.8129`), making `0.5b` `fast_detect_inst` (`0.33%` OOD FPR, CP95 `1.05%`) or cross-model `fast_detect_pair` (`0.50%` OOD FPR, CP95 `1.29%`) stronger candidates than `1.5b` `fast_detect_inst`.
- **Mean-centered `lastde_inst` ranks well overall but collapses in the tail:** it leads clean AUROC at both scales (`0.8870` / `0.8873`), yet drops to `2.93%` / `0.37%` paraphrase AI recall and `3.17%` / `2.17%` pre-2022 OOD FPR (all `19` and `13` false positives sit in `pubmed_biomed`).

*\*Note on Lastde heuristics:* `lastde_inst` and `lastde_plus` in `zeroshot.py` are single-pass approximations inspired by Xu et al. (ICLR 2025). They mean-center token log-likelihoods before phase-space delay embedding, average MDE across scales with `np.mean` (`embed_size=4, epsilon=8, tau_prime=15`) instead of dispersion aggregation, and compute `mean_ll_inst / (1.0 + agg_mde)` and `fast_detect_inst / (1.0 + agg_mde)` without multi-sample conditional token resampling. Because `mean_ll_inst <= 0` while `fast_detect_inst` is signed, higher `agg_mde` shifts `lastde_inst` and negative `fast_detect_inst` upward toward 0 while shrinking positive `fast_detect_inst` downward toward 0. The raw components (`mean_ll_inst`, `fast_detect_inst`, `agg_mde`) are saved in each score cache so alternative combinations can be tested without re-running MPS inference.

## Repository layout

| File | Purpose |
|---|---|
| `fetch_raid.py` | Pulls the balanced RAID sample via Hugging Face `datasets-server` into `data/raid_sample.jsonl` |
| `baseline_ppl.py` | Baseline 1: GPT-2 perplexity, burstiness, and log-rank + logistic regression |
| `baseline_binoculars.py` | Baseline 2: zero-shot Binoculars (`Qwen2.5-0.5B` base / instruct pair) |
| `train_roberta.py` | Baseline 3: fine-tuned `distilroberta-base` classifier with paraphrase source-leak guard |
| `eval_pre2022_human.py` | Pre-2022 human academic OOD false-positive audit and 78-column newline shortcut ablation |
| `hygiene.py` | Strictly defensive deterministic unicode, bidi, NFKC, homoglyph, and whitespace hygiene module |
| `eval_hygiene_ablation.py` | Clean-human false-alert check and SilverSpeak-style homoglyph / zero-width ablation harness |
| `zeroshot.py` | Unified zero-shot scoring (Binoculars, analytic Fast-DetectGPT, and mean-centered Lastde MDE) |
| `eval_zeroshot_scaling.py` | Leak-free `0.5b` / `1.5b` zero-shot scaling evaluation with atomic checkpoints and Clopper-Pearson bounds |
| `tests/` | Unit tests for pre-2022 filtering/metrics, unicode hygiene, and zero-shot scoring (`unittest`) |
| `results/` | Committed JSON outputs from every verified experiment run |

Large caches (`data/`) and trained weights (`models/`) are gitignored and regenerated by the scripts.

## Setup and quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Experiments were run on an Apple Silicon Mac (16 GB unified memory, PyTorch MPS).

```bash
uv sync

# Run unit tests
uv run python -m unittest discover -s tests -v

# Reproduce data + baselines
uv run python fetch_raid.py
uv run python baseline_ppl.py
uv run python baseline_binoculars.py
uv run python train_roberta.py

# Reproduce pre-2022 human OOD audit, hygiene ablation, and zero-shot scaling
uv run python eval_pre2022_human.py
uv run python eval_hygiene_ablation.py
uv run python eval_zeroshot_scaling.py --scales 0.5b 1.5b
```

Copy `.env.example` to `.env` only when running the upcoming Gemini frontier test-set script (never commit `.env`).

## Roadmap

1. **v1 (trustworthy FPR, local):** scale zero-shot Binoculars (`Qwen2.5-1.5B`) alongside analytic Fast-DetectGPT and Lastde++ from the same forward passes; build a `>= 1,000`-document human calibration pool per genre stratum with `GroupShuffleSplit(groups=source_id)` and near-duplicate checks; add Mondrian split-conformal p-values, cross-family agreement, length/OOD abstention, and L2 essay checks (ICNALE, PELIC, ASAP).
2. **v2 (clean supervised training, Colab):** mirror-prompted pre-2022 academic pairs with formatting stripped on both sides; 3-round hard-negative mining; DeBERTa-v3-base vs ModernBERT-base (8k context) vs DistilRoBERTa on non-paraphrase RAID attacks (paraphrase held out); leave-one-model-out and frontier 2025-26 test sets; graded EditLens-style edit-degree head for a four-state output (`AI-generated`, `AI-edited / paraphrased`, `No strong AI signal`, `Inconclusive`).
3. **v3 and web app:** overlapping 3-sentence localization and boundary shift cues for full-length papers, short/mixed document tests, open-model watermark comparison track, and a public web app with clickable signal explanations and zero-storage privacy.

## Known limitations

- **Minimum length (150 words):** texts shorter than 150 words have high likelihood variance and will trigger automatic abstention (`Insufficient text`) rather than forced binary labels. Longer texts and full papers are fully supported (up to 8,192 tokens in a single pass with ModernBERT-base, plus sliding windows for longer papers).
- **Adaptive RL paraphrasers:** RL paraphrasers trained directly against multi-detector reward ensembles (for example, StealthRL, 2026) can transfer across held-out families and severely reduce recall. This detector targets unedited outputs and standard paraphrasers, not adaptive RL adversaries.
- **Watermarks:** watermark detection applies only to open models where the key is known; outputs from commercial chatbots cannot be watermark-verified without the provider's key.
