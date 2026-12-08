# AI Detector Paper

An open-source research codebase for studying commercial AI-writing detection as a black box (starting from Turnitin's September 2026 whitepaper) and building an honest, low-false-positive open detector with a planned public web app.

## Ground rules

- **No probing or scraping commercial detectors.** Every Turnitin figure referenced in the accompanying paper comes from public documentation or peer-reviewed independent evaluations.
- **No evasion tools.** Watermark robustness and homoglyph/zero-width tests live strictly inside evaluation harnesses to test and harden the detector, never in runtime preprocessing or as standalone bypassers.
- **Evidence, never proof.** A universal 100% AI detector is impossible as model distributions approach human text (Sadasivan et al., 2023). The v1 goal is bounded human false positives (**`<= 1.0%` per calibrated domain stratum** on `>= 150`-word scored documents, proven by exact one-sided 95% Clopper-Pearson upper bounds; proving `<= 0.5%` requires a v2 OOD pool expansion, see `docs/ad16_calibration_spec.md`) paired with explicit abstention (`Inconclusive`) on short, out-of-distribution, or disputed inputs.

## Empirical results so far

All 95% confidence intervals below come from paired `source_id`-grouped bootstrap resampling (`2,000` resamples, `seed = 13`, cached scores only, `results/validity_bootstrap_ci.json` and `results/formatting_probe.json`).

### Pre-registered result: `locked_v2` (`results/locked_v2_eval.json`, `docs/preregistration_v2.md`)

This is the pre-registered, scored-once result. The plan (`docs/preregistration_v2.md`, SHA-256 `eca7c07f9bc2c851e53f0d920ba8a40f3da25f52521e0ed16a3d68a923474277`) was frozen before any detector saw `data/locked_v2.jsonl` (SHA-256 `5e45f1c85f3ac397ee6ff8db2694e99e0f05b5ba9c10d128c8cf2df0e0d0637c`): configuration **fisher / lastde_inst + distilroberta_v1_clean / covariate_ols**, refit on the full `>= 150`-word `cal` pool (`749` / `976` / `900`), `alpha_ai = alpha_short = 0.0015`, chosen from `select` + `val_cal` and binomial power alone. `locked_v2` holds `1,857` new human documents disjoint from every earlier split; `general` uses sources outside RAID (PG-19, Wikipedia 2022-03, CNN, Reddit TL;DR, Amazon reviews), and the `student_l2` essays are new essays on the 11 prompts of the retired `locked_ood_test`. The old `locked_ood_test` (section 0) is retired as burned.

**All three strata pass the `CP95 <= 1.0%` ship gate** (`1 + 0 + 1` flagged humans, `2 / 1,857` pooled, `0.11%`, CP95 `0.34%`). Joint confidence is `>= 85%` (Bonferroni; `~86%` if strata independent); the Bonferroni column also stays under `1%`. Flagged: one PubMed abstract (`pubmed_u:10694331`) and one Wikipedia lead (`wiki20220301:29538515`). The price is abstention: `29-43%` of human documents end `Inconclusive`, and recall on frontier (Gemini) text is near zero.

| Genre (stratum) | Human FPR `>=150w` | Bonferroni 3-strata upper | Gate | Abstention |
|---|---:|---:|---|---:|
| `academic_stem` | 0.15% (1/660, CP95 0.72%) | 0.91% | pass | 42.58% |
| `student_l2` | 0.00% (0/547, CP95 0.55%) | 0.75% | pass | 29.43% |
| `general` | 0.15% (1/650, CP95 0.73%) | 0.93% | pass | 42.31% |

#### `locked_v2` human FPR by source

Per-source cells are too small to certify `1%` on their own (130-330 docs). Picking the wrong genre still matters: `student_l2` essays scored as `general` flag `4 / 547` (`0.73%`, CP95 `1.67%`); every other wrong pick flags none but abstains on `63-100%` of documents (`wrong_genre_human` in the JSON).

| Stratum / slice / value | Human FPR | Abstention |
|---|---:|---:|
| `academic_stem` / by_source_domain / `arxiv_cs` | 0.00% (0/165, CP95 1.80%) | 47.88% |
| `academic_stem` / by_source_domain / `arxiv_non_cs` | 0.00% (0/165, CP95 1.80%) | 34.55% |
| `academic_stem` / by_source_domain / `pubmed_biomed` | 0.30% (1/330, CP95 1.43%) | 43.94% |
| `academic_stem` / by_length_bin / `150_299` | 0.16% (1/634, CP95 0.75%) | 42.74% |
| `academic_stem` / by_length_bin / `300_plus` | 0.00% (0/26, CP95 10.88%) | 38.46% |
| `student_l2` / by_source_domain / `ellipse_ell` | 0.00% (0/547, CP95 0.55%) | 29.43% |
| `student_l2` / by_proficiency_band / `high (>= 4.0)` | 0.00% (0/83, CP95 3.54%) | 65.06% |
| `student_l2` / by_proficiency_band / `low (<= 2.5)` | 0.00% (0/164, CP95 1.81%) | 10.98% |
| `student_l2` / by_proficiency_band / `mid (3.0-3.5)` | 0.00% (0/300, CP95 0.99%) | 29.67% |
| `student_l2` / by_length_bin / `150_299` | 0.00% (0/141, CP95 2.10%) | 23.40% |
| `student_l2` / by_length_bin / `300_plus` | 0.00% (0/406, CP95 0.74%) | 31.53% |
| `general` / by_source_domain / `books` | 0.00% (0/130, CP95 2.28%) | 27.69% |
| `general` / by_source_domain / `news` | 0.00% (0/130, CP95 2.28%) | 80.77% |
| `general` / by_source_domain / `reddit` | 0.00% (0/130, CP95 2.28%) | 34.62% |
| `general` / by_source_domain / `reviews` | 0.00% (0/130, CP95 2.28%) | 7.69% |
| `general` / by_source_domain / `wiki` | 0.77% (1/130, CP95 3.60%) | 60.77% |
| `general` / by_length_bin / `150_299` | 0.23% (1/444, CP95 1.06%) | 32.21% |
| `general` / by_length_bin / `300_plus` | 0.00% (0/206, CP95 1.44%) | 64.08% |

#### Same frozen configuration on the AI test sets (context only)

Recall does not enter the pass/fail call. At `alpha = 0.0015` the clean RAID recall stays near the v0.8.0 run, but Gemini text is almost never flagged; `2 / 49` AI-polished human essays are flagged against `0 / 49` of the same essays unpolished.

| AI test set | AI flagged `>=150w` |
|---|---:|
| RAID test clean | 74.42% [67.46%, 80.46%] |
| RAID paraphrase, matched (`abstracts` + `reviews`) | 30.19% [16.67%, 44.65%] |
| RAID non-paraphrase attacks | 66.67% (78/117) |
| Gemini `academic_abstract` | 0 / 50 |
| Gemini `ellipse_ell_style` | 1 / 50 |
| Gemini `ellipse_plain` | 0 / 49 |
| Gemini `ellipse_polished_human` | 2 / 49 |

### 0. Held-out results for the selected configuration (`eval_calibration.py`, `results/calibration_selection.json`)

Every choice below was made on `select` (one third of the `>= 150`-word `cal` pool, group-split per stratum) plus RAID `val_cal`; `locked_ood_test`, RAID `test`, and `paraphrase_test` were scored once, after the choice (protocol: `docs/ad16_calibration_spec.md` section 5). The selected configuration is **fisher / lastde_inst / covariate_ols**: `AI-generated` when one Fisher-combined conformal p-value (`p_comb`) from `lastde_inst` (Qwen2.5-0.5B) and `distilroberta_v1_clean` is small enough, `No strong AI signal` only when each family's own p is `> 0.20`, both length-standardized with the v1 OLS model, thresholded at `alpha_ai = 0.005` (`alpha_short = 0.002` on 150-299 words). It passed the selection gate (0 / 884 `select` humans and 0 / 281 `val_cal` humans flagged) with the highest `val_cal` AI recall of the 26 passing configs (`65.66%`; best AND rule `and / lastde_inst / zs_covariate_ols` reached `34.34%`).

**Headline (locked):** clean RAID AI recall `75.00%` `[68.26%, 81.18%]` (`>= 150` words) and domain-matched paraphrase recall `32.08%` `[18.18%, 46.30%]`, at `1` false positive in each locked human stratum (`3 / 1,056` overall, `0.28%`, CP95 `0.73%`). **No stratum passes the per-stratum `CP95 <= 1.0%` ship gate any more** (`1.54%`, `1.21%`, `1.31%`), and clean RAID humans show `2 / 298` flags (CP95 `2.10%`). The `select` split (250-334 humans per stratum) was too small to see a `~0.3%` FPR; the v0.7.0 "0 / 1,056" result in section 7 came from choosing on the locked split itself. Per-stratum one-sided 95% bounds give joint confidence `>= 85%` across the three strata (Bonferroni; `~86%` if strata independent); the Bonferroni column gives 95% joint coverage.

| Genre (stratum) | `cal_fit` / `select` n | Locked OOD `>=150w` FPR | Bonferroni 3-strata upper | Abstention |
|---|---:|---:|---:|---:|
| `academic_stem` | 499 / 250 | 0.33% (1/307, CP95 1.54%) | 1.95% | 40.07% |
| `student_l2` | 642 / 334 | 0.26% (1/389, CP95 1.21%) | 1.54% | 25.96% |
| `general` | 600 / 300 | 0.28% (1/360, CP95 1.31%) | 1.67% | 29.17% |

#### Selected configuration: AI recall and human flags on locked RAID tests

| Locked set | AI recall `>=150w` | Human flagged |
|---|---:|---:|
| RAID test clean | 75.00% [68.26%, 81.18%] | 0.67% (2/298, CP95 2.10%) |
| RAID paraphrase, matched (`abstracts` + `reviews`) | 32.08% [18.18%, 46.30%] | 0.00% (0/205, CP95 1.45%) |
| RAID non-paraphrase attacks | 68.38% (80/117) | 0.00% (0/27, CP95 10.50%) |
| RAID paraphrase `abstracts` | 42.86% (9/21) | 0.00% (0/117, CP95 2.53%) |
| RAID paraphrase `books` | 10.00% (3/30) | - |
| RAID paraphrase `news` | 47.83% (11/23) | - |
| RAID paraphrase `reddit` | 21.28% (10/47) | - |
| RAID paraphrase `reviews` | 25.00% (8/32) | 0.00% (0/88, CP95 3.35%) |
| RAID paraphrase `wiki` | 64.71% (33/51) | - |

#### FPR vs recall over alpha (`select` + `val_cal` only)

`alpha_short` stays at `0.002` so short texts keep the strict `k = 0` rule (`0.0015` is below `1 / (n_cal_fit + 1)` in `academic_stem`, so it flags nothing here; on the full cal pool it becomes reachable). Above `alpha_ai = 0.005` the `select` humans start to be flagged.

| `alpha_ai` | `alpha_short` | `select` human FP | `val_cal` human FP | `val_cal` AI recall `>=150w` |
|---:|---:|---:|---:|---:|
| 0.0015 | 0.0015 | 0 / 884 | 0 / 281 | 0.00% (0/265) |
| 0.002 | 0.002 | 0 / 884 | 0 / 281 | 65.28% (173/265) |
| 0.003 | 0.002 | 0 / 884 | 0 / 281 | 65.28% (173/265) |
| 0.005 | 0.002 | 0 / 884 | 0 / 281 | 65.66% (174/265) |
| 0.01 | 0.002 | 1 / 884 | 0 / 281 | 67.92% (180/265) |
| 0.02 | 0.002 | 5 / 884 | 0 / 281 | 69.81% (185/265) |
| 0.05 | 0.002 | 17 / 884 | 0 / 281 | 73.58% (195/265) |

#### Wrong-genre matrix (locked, selected configuration)

The user picks the genre; there is no router. Each locked doc was scored under all three genres. Picking `general` for a `student_l2` essay raises human flags to `4 / 389` (`1.03%`); picking `student_l2` or `academic_stem` for RAID `general` AI text drops recall from `74.17%` to `28.48%` / `3.97%`.

| True genre | Picked genre | Locked human FPR `>=150w` | RAID clean AI recall | Gemini AI recall |
|---|---|---:|---:|---:|
| `academic_stem` | `academic_stem` | 0.33% (1/307, CP95 1.54%) | 80.95% (17/21) | 0.00% (0/44) |
| `academic_stem` | `student_l2` | 0.00% (0/307, CP95 0.97%) | 14.29% (3/21) | 0.00% (0/44) |
| `academic_stem` | `general` | 0.33% (1/307, CP95 1.54%) | 80.95% (17/21) | 2.27% (1/44) |
| `student_l2` | `academic_stem` | 0.00% (0/389, CP95 0.77%) | - | 0.00% (0/99) |
| `student_l2` | `student_l2` | 0.26% (1/389, CP95 1.21%) | - | 8.08% (8/99) |
| `student_l2` | `general` | 1.03% (4/389, CP95 2.34%) | - | 34.34% (34/99) |
| `general` | `academic_stem` | 0.00% (0/360, CP95 0.83%) | 3.97% (6/151) | - |
| `general` | `student_l2` | 0.00% (0/360, CP95 0.83%) | 28.48% (43/151) | - |
| `general` | `general` | 0.28% (1/360, CP95 1.31%) | 74.17% (112/151) | - |

#### Gemini test set (`data/ai_eval_gemini.jsonl`, selected configuration)

Partial run: the free-tier Gemini API stopped generation (429 quota, then 503 overload) after `198` of the planned `600` rows (`49-50` per cell; `6` rows from `gemini-3.5-flash`, the rest from `gemini-3.5-flash-lite`, because the free tier allows only 20 `gemini-3.5-flash` requests per day). Rerunning `generate_ai_eval.py` resumes where it stopped. Only one frontier vendor (Google) is covered. Most Gemini texts end as `Inconclusive` (`p_comb` above `alpha_ai = 0.005`, or `alpha_short` on 150-299 words, while at least one family's p is `<= 0.20`; mostly `0.005 < p_comb <= 0.20`), so `student_l2` AI recall is low and the `academic_abstract` cell is never flagged; `4 / 49` AI-polished human essays were flagged, against `1 / 49` for the same essays before polishing (a human false positive outside the locked set).

| Gemini cell | Genre | Flagged `AI-generated` | Abstained |
|---|---|---:|---:|
| `ellipse_plain` | `student_l2` | 12.24% (6/49) | 87.76% |
| `ellipse_ell_style` | `student_l2` | 4.00% (2/50) | 90.00% |
| `academic_abstract` | `academic_stem` | 0.00% (0/50) | 94.00% |
| `ellipse_polished_human` | `student_l2` | 8.16% (4/49) | 91.84% |
| Source human essays of `ellipse_polished_human`, unpolished | `student_l2` | 2.04% (1/49) | - |

### 1. RAID baselines (2,406-row balanced sample, seed 13)

Three baseline detectors were evaluated on clean RAID (`abstracts`, `books`, `news`; 6 chat models; `n_test = 540`) and on paraphrased RAID texts (`results/baseline_ppl.json`, `results/baseline_binoculars.json`, `results/roberta.json`, and `results/validity_bootstrap_ci.json`). `baseline_ppl.py` and `baseline_binoculars.py` scored all `604` paraphrased rows, while `train_roberta.py` dropped `91` paraphrased rows whose `source_id` appeared in training (`n = 513`).

| Detector | Clean AUROC (95% CI) | Clean TPR at 1% FPR (95% CI) | Paraphrased n | Paraphrased AUROC (95% CI) | Paraphrased AI recall (95% CI) | AI-paraphrased human flagged |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 perplexity + LR (`baseline_ppl.py`) | 0.9226 [0.8958, 0.9470] | 0.6778 [0.6182, 0.7336] | 604 | 0.8065 [0.7668, 0.8439] | 0.4770 [0.4164, 0.5372] | 0.0900 |
| Binoculars Qwen2.5-0.5B (`baseline_binoculars.py`) | 0.8894 [0.8566, 0.9169] | 0.5481 [0.4908, 0.6087] | 604 | **0.8765** [0.8457, 0.9037] | 0.7204 [0.6656, 0.7698] | 0.1433 |
| DistilRoBERTa (`train_roberta.py`) | **0.9983** [0.9954, 1.0000] | **0.9926** [0.9813, 1.0000] | 513 | 0.8449 [0.8072, 0.8803] | **0.8016** [0.7451, 0.8538] | 0.2529 |

*Pairwise checks and caveats:* On clean test, `DistilRoBERTa > PPL+LR > Binoculars` all exclude `0` in paired CIs, but Baseline 3's `0.9983` clean AUROC is inflated by in-distribution evaluation, row-level `source_id` overlap in the clean split, test-set threshold fitting, and the formatting shortcut proved below. On the shared leak-free `n = 513` paraphrase subset, Binoculars (`0.8869`) beats GPT-2 PPL+LR (`0.8017`; diff `+0.0852 [+0.0441, +0.1289]`), while Binoculars vs DistilRoBERTa (`0.8449`; diff `+0.0419 [-0.0029, +0.0877]`) and DistilRoBERTa vs PPL+LR (`+0.0432 [-0.0178, +0.1017]`) are within noise.

### 2. Pre-2022 human academic OOD check and causal newline shortcut (`eval_pre2022_human.py`)

Evaluated all three baselines (at their clean-RAID 1% FPR thresholds) on **600 verified pre-November-2022 human academic texts** with zero overlap against RAID (`results/pre2022_human_eval.json`): 300 pre-2019 PubMedQA biomedical papers, 200 non-CS arXiv abstracts (2019 to 2021), and 100 CS arXiv abstracts (2019 to 2021).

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
| GPT-2 PPL + LR | 10% homoglyphs (with hygiene)* | **0.8918** | **0.69** | **0.05** | 1.00 | 1.00 |
| GPT-2 PPL + LR | 10% zero-width (no hygiene) | 0.4295 | 0.00 | 0.01 | - | - |
| GPT-2 PPL + LR | 10% zero-width (with hygiene)* | **0.8918** | **0.69** | **0.05** | 1.00 | 0.98 |

*Note on `ppl_lr` human FPR:* `baseline_ppl.py` was trained and thresholded on raw RAID text and treats `\n+` as sentence boundaries for burstiness, so unwrapping hard RAID `\n` line breaks raises its clean human FPR from `0.01` to `0.05` (while Binoculars stays at `0.01`). All v1 and v2 pipelines run `hygiene.clean_hygiene()` before training and calibration.

### 4. Zero-shot scaling, Fast-DetectGPT, and Lastde (`zeroshot.py`, `eval_zeroshot_scaling.py`, `eval_validity_audit.py`)

Scored all `2,945` unique documents after `hygiene.clean_hygiene()` using `Qwen2.5-0.5B` and `Qwen2.5-1.5B` base/instruct pairs (fp16 on MPS; chunked fp32 logits, `use_cache=False`, atomic 200-doc checkpoints; `1.5b` finished in `2,146.0s`). Clean RAID is split 50/50 with `GroupShuffleSplit(groups=source_id, random_state=13)` into disjoint calibration (`n = 908`, `443` human) and locked test (`n = 889`, `457` human) sets with zero `source_id` overlap; `56` paraphrased rows sharing a calibration `source_id` are dropped (`n = 548` remaining, balanced across `abstracts`, `books`, and `news`). All `1%` and `5%` FPR thresholds are frozen on calibration only (`results/zeroshot_scaling.json`, 95% CIs from `results/validity_bootstrap_ci.json`).

| Scale | Statistic | Clean AUROC (95% CI) | GPT-4 AUROC (95% CI) | Clean TPR @cal 1% (95% CI) | Test FPR @cal 1% | Paraphrase AUROC (95% CI) | Para AI recall (95% CI) | Pre-2022 OOD FPR (n=600) | OOD CP95 upper |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5b` | `binoculars` | 0.8530 [0.8252, 0.8796] | 0.7919 [0.7343, 0.8463] | **56.25%** [51.38%, 61.29%] | 0.66% | 0.8726 [0.8416, 0.9020] | 68.13% [62.32%, 73.55%] | 1.33% (8) | 2.39% |
| `0.5b` | `fast_detect_pair` | 0.8481 [0.8209, 0.8748] | 0.7881 [0.7307, 0.8407] | 49.07% [44.42%, 53.97%] | 0.66% | 0.8126 [0.7743, 0.8483] | 64.47% [58.55%, 70.07%] | 0.50% (3) | 1.29% |
| `0.5b` | `fast_detect_base` | 0.8299 [0.8007, 0.8581] | 0.7395 [0.6790, 0.7958] | 42.36% [37.58%, 47.05%] | 0.66% | 0.7965 [0.7575, 0.8325] | 60.44% [54.18%, 66.29%] | 0.50% (3) | 1.29% |
| `0.5b` | `fast_detect_inst` | 0.8501 [0.8241, 0.8760] | 0.7830 [0.7323, 0.8304] | 48.15% [43.71%, 52.62%] | 0.66% | 0.8094 [0.7727, 0.8454] | 60.07% [54.04%, 65.82%] | **0.33%** (2) | **1.05%** |
| `0.5b` | `lastde_inst` | 0.8870 [0.8641, 0.9102] | **0.8388** [0.7905, 0.8825] | 32.64% [28.02%, 37.47%] | 0.88% | 0.7513 [0.7046, 0.7943] | 2.93% [1.09%, 5.15%] | 3.17% (19) | 4.61% |
| `0.5b` | `lastde_plus` | 0.8505 [0.8243, 0.8764] | 0.7837 [0.7334, 0.8313] | 50.00% [45.43%, 54.59%] | 0.66% | 0.8178 [0.7816, 0.8532] | 62.64% [56.27%, 68.52%] | 0.50% (3) | 1.29% |
| `1.5b` | `binoculars` | 0.8464 [0.8191, 0.8720] | 0.8090 [0.7517, 0.8637] | 51.62% [47.03%, 56.37%] | 0.44% | **0.8827** [0.8534, 0.9114] | **72.16%** [66.78%, 77.78%] | 1.33% (8) | 2.39% |
| `1.5b` | `fast_detect_pair` | 0.8414 [0.8137, 0.8670] | 0.8084 [0.7524, 0.8612] | 42.13% [37.47%, 46.71%] | **0.22%** | 0.8220 [0.7863, 0.8560] | 64.84% [59.02%, 70.55%] | 0.50% (3) | 1.29% |
| `1.5b` | `fast_detect_base` | 0.8279 [0.7995, 0.8536] | 0.7665 [0.7074, 0.8217] | 42.82% [38.24%, 47.54%] | **0.22%** | 0.8048 [0.7673, 0.8408] | 65.20% [59.35%, 70.79%] | 0.67% (4) | 1.52% |
| `1.5b` | `fast_detect_inst` | 0.8128 [0.7838, 0.8395] | 0.7395 [0.6788, 0.8011] | 42.13% [37.56%, 46.57%] | **0.22%** | 0.7571 [0.7157, 0.7970] | 60.07% [54.07%, 65.84%] | 0.50% (3) | 1.29% |
| `1.5b` | `lastde_inst` | **0.8873** [0.8644, 0.9100] | 0.8187 [0.7751, 0.8623] | 32.87% [28.34%, 37.62%] | 0.44% | 0.7345 [0.6872, 0.7800] | 0.37% [0.00%, 1.13%] | 2.17% (13) | 3.42% |
| `1.5b` | `lastde_plus` | 0.8129 [0.7842, 0.8397] | 0.7402 [0.6794, 0.8015] | 40.51% [35.93%, 45.07%] | **0.22%** | 0.7680 [0.7271, 0.8082] | 60.81% [54.72%, 66.42%] | 0.50% (3) | 1.29% |

#### Pairwise paired-bootstrap 95% CIs (`results/validity_bootstrap_ci.json`)

| Comparison | Clean AUROC diff (95% CI) | GPT-4 AUROC diff (95% CI) | Clean TPR @cal 1% diff (95% CI) | Paraphrase AUROC diff (95% CI) | Para AI recall diff (95% CI) |
|---|---:|---:|---:|---:|---:|
| `1.5b - 0.5b` (`binoculars`) | -0.0065 [-0.0221, +0.0082] | +0.0171 [-0.0232, +0.0576] | **-0.0463** [-0.0845, -0.0091] | +0.0101 [-0.0103, +0.0305] | +0.0403 [+0.0000, +0.0824] |
| `1.5b - 0.5b` (`fast_detect_pair`) | -0.0067 [-0.0214, +0.0078] | +0.0203 [-0.0208, +0.0614] | **-0.0694** [-0.1051, -0.0345] | +0.0095 [-0.0126, +0.0318] | +0.0037 [-0.0406, +0.0482] |
| `1.5b - 0.5b` (`fast_detect_base`) | -0.0021 [-0.0172, +0.0129] | +0.0270 [-0.0153, +0.0707] | +0.0046 [-0.0316, +0.0412] | +0.0084 [-0.0144, +0.0324] | **+0.0476** [+0.0071, +0.0916] |
| `1.5b - 0.5b` (`fast_detect_inst`) | **-0.0374** [-0.0540, -0.0215] | -0.0435 [-0.0902, +0.0018] | **-0.0602** [-0.0989, -0.0189] | **-0.0523** [-0.0819, -0.0250] | +0.0000 [-0.0512, +0.0478] |
| `1.5b - 0.5b` (`lastde_inst`) | +0.0003 [-0.0055, +0.0064] | **-0.0201** [-0.0389, -0.0001] | +0.0023 [-0.0258, +0.0280] | **-0.0168** [-0.0288, -0.0052] | **-0.0256** [-0.0458, -0.0075] |
| `1.5b - 0.5b` (`lastde_plus`) | **-0.0376** [-0.0540, -0.0216] | -0.0435 [-0.0898, +0.0022] | **-0.0949** [-0.1321, -0.0546] | **-0.0498** [-0.0793, -0.0218] | -0.0183 [-0.0684, +0.0331] |
| `binoculars - fast_detect_pair` (`0.5b`) | **+0.0048** [+0.0012, +0.0086] | +0.0038 [-0.0050, +0.0127] | **+0.0718** [+0.0405, +0.1033] | **+0.0600** [+0.0420, +0.0788] | +0.0366 [+0.0000, +0.0735] |
| `binoculars - fast_detect_pair` (`1.5b`) | **+0.0050** [+0.0013, +0.0086] | +0.0006 [-0.0072, +0.0077] | **+0.0949** [+0.0647, +0.1261] | **+0.0607** [+0.0431, +0.0788] | **+0.0733** [+0.0372, +0.1119] |
| `lastde_inst - binoculars` (`0.5b`) | **+0.0340** [+0.0100, +0.0591] | +0.0469 [-0.0233, +0.1176] | **-0.2361** [-0.2929, -0.1734] | **-0.1213** [-0.1652, -0.0826] | **-0.6520** [-0.7044, -0.5921] |
| `lastde_inst - binoculars` (`1.5b`) | **+0.0408** [+0.0143, +0.0663] | +0.0097 [-0.0629, +0.0804] | **-0.1875** [-0.2506, -0.1224] | **-0.1482** [-0.1967, -0.1029] | **-0.7179** [-0.7729, -0.6618] |

#### Per-domain paraphrase breakdown (`results/validity_bootstrap_ci.json`)

The cached `AD-44` paraphrase test (`n = 548` from `data/raid_sample.jsonl`) is balanced across three domains (`abstracts`: `87` human / `91` AI, `books`: `97` / `91`, `news`: `91` / `91`). By contrast, the newer `data/raid_expanded.jsonl` `paraphrase_test` (`n = 479`, not yet scored in `data/zeroshot_*_scores.parquet`, only `17/479` cached) has a domain confound: human paraphrase rows come only from `abstracts` (`117`) and `reviews` (`88`), while AI rows span all 6 domains. Per `docs/ad16_calibration_spec.md`, once `raid_expanded.jsonl` is scored in `AD-16`, paraphrase AUROC must be reported restricted to `abstracts + reviews` alongside per-domain AI recall rather than as an unadjusted 6-domain pool.

| Scale | Statistic | `abstracts` AUROC (95% CI) | `abstracts` AI recall (95% CI) | `books` AUROC (95% CI) | `books` AI recall (95% CI) | `news` AUROC (95% CI) | `news` AI recall (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| `0.5b` | `binoculars` | 0.9223 [0.8734, 0.9615] | 82.42% [73.74%, 90.70%] | 0.8736 [0.8223, 0.9192] | 60.44% [50.00%, 70.84%] | 0.8309 [0.7632, 0.8871] | 61.54% [51.14%, 71.74%] |
| `0.5b` | `fast_detect_pair` | 0.8696 [0.8112, 0.9217] | 69.23% [58.89%, 79.55%] | 0.8082 [0.7438, 0.8647] | 58.24% [47.25%, 69.57%] | 0.7687 [0.6922, 0.8365] | 65.93% [55.55%, 75.56%] |
| `0.5b` | `fast_detect_inst` | 0.8642 [0.8005, 0.9186] | 59.34% [49.41%, 70.12%] | 0.7955 [0.7293, 0.8565] | 53.85% [43.01%, 65.22%] | 0.7826 [0.7077, 0.8513] | 67.03% [56.81%, 76.92%] |
| `1.5b` | `binoculars` | 0.9272 [0.8801, 0.9647] | 82.42% [73.63%, 91.01%] | 0.8872 [0.8380, 0.9301] | 70.33% [61.80%, 78.72%] | 0.8349 [0.7657, 0.8954] | 63.74% [53.26%, 74.71%] |
| `1.5b` | `fast_detect_pair` | 0.8796 [0.8233, 0.9271] | 69.23% [58.71%, 80.24%] | 0.8245 [0.7644, 0.8783] | 60.44% [50.55%, 70.33%] | 0.7623 [0.6900, 0.8298] | 64.84% [54.65%, 74.74%] |
| `1.5b` | `fast_detect_inst` | 0.8348 [0.7691, 0.8922] | 63.74% [52.81%, 74.47%] | 0.7426 [0.6752, 0.8082] | 51.65% [41.49%, 62.37%] | 0.7000 [0.6242, 0.7752] | 64.84% [54.44%, 74.47%] |

- **`0.5b -> 1.5b` cross-model scaling is mostly within noise:** for `binoculars`, changes on GPT-4 AUROC (`+0.0171 [-0.0232, +0.0576]`), paraphrase AUROC (`+0.0101 [-0.0103, +0.0305]`), paraphrase AI recall (`+0.0403 [+0.0000, +0.0824]`), and clean AUROC (`-0.0065 [-0.0221, +0.0082]`) are all within noise. `1.5b` significantly lowers clean TPR@1% (`-0.0463`), `llama-chat` AUROC (`-0.0464 [-0.0724, -0.0205]`), and AI-paraphrased human flags (`-0.0327 [-0.0655, -0.0036]`), while shifts on `cohere-chat`, `chatgpt`, `mistral-chat`, and `mpt-chat` are within noise. For `fast_detect_pair`, GPT-4 AUROC (`+0.0203`) and paraphrase AUROC (`+0.0095`) are also within noise, while clean TPR@1% drops (`-0.0694`).
- **White-box `fast_detect_inst` and `lastde_plus` drop significantly at `1.5b`:** clean AUROC (`-0.0374` / `-0.0376`), clean TPR@1% (`-0.0602` / `-0.0949`), and paraphrase AUROC (`-0.0523` / `-0.0498`) all fall outside zero while AI-paraphrased human flags rise (`+0.1018` / `+0.0582`).
- **`binoculars` beats `fast_detect_pair` reliably:** at both scales, `binoculars` beats `fast_detect_pair` on clean AUROC (`+0.0048` / `+0.0050`), clean TPR@1% (`+0.0718` / `+0.0949`), and paraphrase AUROC (`+0.0600` / `+0.0607`), plus paraphrase AI recall at `1.5b` (`+0.0733`; `0.5b` `+0.0366` touches zero and is within noise). GPT-4 AUROC differences are within noise at both scales.
- **`lastde_inst` ranks highest on clean AUROC but collapses in the tail:** it beats `binoculars` on clean AUROC at both scales (`+0.0340` / `+0.0408`; GPT-4 AUROC is within noise), yet drops sharply on clean TPR@1% (`-0.2361` / `-0.1875`) and paraphrase AUROC (`-0.1213` / `-0.1482`), with `2.93%` / `0.37%` paraphrase AI recall and `3.17%` / `2.17%` pre-2022 OOD FPR (all `19` and `13` false positives sit in `pubmed_biomed`).

*Note on Lastde heuristics:* `lastde_inst` and `lastde_plus` in `zeroshot.py` are single-pass approximations inspired by Xu et al. (ICLR 2025). They mean-center token log-likelihoods before phase-space delay embedding, average MDE across scales with `np.mean` (`embed_size=4, epsilon=8, tau_prime=15`) instead of dispersion aggregation, and compute `mean_ll_inst / (1.0 + agg_mde)` and `fast_detect_inst / (1.0 + agg_mde)` without multi-sample conditional token resampling. Because `mean_ll_inst <= 0` while `fast_detect_inst` is signed, higher `agg_mde` shifts `lastde_inst` and negative `fast_detect_inst` upward toward 0 while shrinking positive `fast_detect_inst` downward toward 0. The raw components (`mean_ll_inst`, `fast_detect_inst`, `agg_mde`) are saved in each score cache so alternative combinations can be tested without re-running MPS inference.

### 5. Expanded RAID and v1 human calibration pool (`build_calibration_pool.py`)

`build_calibration_pool.py` assembles two permissive-licensed, hygiene-cleaned, MinHash-deduplicated datasets without modifying legacy `data/raid_sample.jsonl` or `data/pre2022_human.jsonl` (`results/calibration_pool_manifest.json`). All upstream dataset fetches are pinned to immutable commit revisions (`liamdugan/raid` `865cac74`, `qiaojin/PubMedQA` `9001f285`, `gfissore/arxiv-abstracts-2021` `e4c5fbd4`, `scrosseye/ELLIPSE-Corpus` `710963bb`, plus `Content-Length`/`ETag` checks for `train_none.csv`). Deduplication uses 128-permutation LSH (`32` bands of `4` rows, 5-word lowercase alphanumeric shingles) with exact Jaccard verification (`>= 0.50`) plus exact normalized SHA-256 and 120-character prefix checks; external human strata (`academic_stem` and `student_l2`) are also checked against the `2,406` legacy RAID reference rows.

| Dataset / Stratum | Sources & licenses | `cal` n (CP95 @0 FP) | `locked_ood_test` n (CP95 @0 FP) | Grouping & stratification | Clean hygiene notices |
|---|---|---:|---:|---|---:|
| `academic_stem` | `PubMedQA:pqa_unlabeled` (MIT), `arxiv-abstracts-2021` (CC0-1.0) | 1,000 (0.00299) | 400 (0.00746) | 700 PubMed + 700 arXiv (`140`/yr across 2017 to 2021, 38 year-months, 50/50 CS vs non-CS) | 0 / 1,400 |
| `student_l2` | `ELLIPSE-Corpus` train split (CC-BY-4.0, pre-Nov-2022 ELL grades 8 to 12) | 1,000 (0.00299) | 400 (0.00746) | 44 distinct prompts (`33` `cal`, `11` `locked_ood_test`, `0` overlap); `Overall` `1.0` to `5.0` | 0 / 1,400 |
| `general` | `liamdugan/raid` clean `human` (MIT) | 1,000 (0.00299) | 400 (0.00746) | `200` `cal` + `80` OOD per domain (`books`, `news`, `reddit`, `reviews`, `wiki`) | 0 / 1,400 |

- **AD-16 calibration spec (`docs/ad16_calibration_spec.md`):** Because texts under 150 words abstain (`Insufficient text`), `AD-16` calibrates strictly on the `>= 150`-word calibration documents in three stratum-level Mondrian cells (`academic_stem`: `n = 749`, CP95 @0 FP `0.40%`; `student_l2`: `n = 976`, `0.31%`; `general`: `n = 900`, `0.33%`) with `log(word_count)` as a continuous location-scale covariate and `alpha_short = 0.002` on `150–299` words. On `>= 150`-word locked OOD tests (`307`, `389`, and `360`), all three strata clear `n >= 299` to prove the v1 `<= 1.0%` FPR target at 0 FP (`0.97%`, `0.77%`, `0.83%`).
- **Expanded RAID (`data/raid_expanded.jsonl`, `3,925` rows, `2,634` unique `source_id`s):** covers all 6 English prose domains (`abstracts`, `books`, `news`, `reddit`, `reviews`, `wiki`; excludes `poetry`, `recipes`, and non-English/code `extra`), 6 chat models plus human, clean text, 10 non-paraphrase attacks, and held-out `paraphrase_test`. Strict `GroupShuffleSplit(groups=source_id)` yields `train = 2,052` (`1,004` human, `1,048` AI), `val_cal = 676` (`321` human, `355` AI), `test = 718` (`325` human, `393` AI), and `paraphrase_test = 479` (`205` human, `274` AI).
- **Verified zero leakage and dedup drops:** `0` cross-split `source_id` overlaps, `0` internal `calibration_pool` near-duplicates, `0` cross-split near-duplicates, `0` `academic_stem` overlaps against RAID (expanded or legacy), and `0` ELLIPSE prompt overlaps.
- **License and coverage notes:** non-commercial corpora (`PELIC`, CC-BY-NC-ND-4.0; `ICNALE`, CC-BY-NC-ND-3.0) stay out of `AD-14` (`PELIC` is reserved strictly for research-only L2 checks in `AD-20`). In `paraphrase_test`, AI paraphrases span all 6 domains while the `205` human paraphrase rows come from `abstracts` (`117`) and `reviews` (`88`), so future `raid_expanded` paraphrase AUROC must be restricted to `abstracts + reviews` alongside per-domain AI recall.
- **Hygiene recall check:** `0 / 4,200` false alerts on `calibration_pool.jsonl`; `224` integrity notices across `raid_expanded.jsonl` (`223` `homoglyph` / `zero_width_space` rows plus `1` clean human `wiki` row with `6` anomalous characters).

### 6. Formatting-only shortcut probe on expanded RAID (`eval_validity_audit.py`, `results/formatting_probe.json`)

To measure how far RAID can be separated by surface formatting alone (extending the `AD-30` newline shortcut finding), we trained a 10-feature logistic regression strictly on formatting counts and ratios (`newline_count`, `newline_density`, `double_newline_count`, `curly_quote_density`, `straight_quote_density`, `curly_quote_share`, `double_space_count`, `trailing_whitespace_lines`, `space_before_punct_count`, `non_ascii_ratio`) using `raid_expanded` `train` (`n = 2,052`) and evaluated on `test` (`n = 718`), comparing raw text (`data/v1_sources/`) against default `hygiene.clean_hygiene()` (which preserves `\n\n`) and `hygiene.clean_hygiene(collapse_newlines=True)`.

| Domain (`raid_expanded` test) | Raw text AUROC (95% CI) | After `clean_hygiene()` AUROC (95% CI) | After `collapse_newlines=True` AUROC (95% CI) |
|---|---:|---:|---:|
| **Overall (`n = 718`)** | **0.9360** [0.9166, 0.9535] | **0.9034** [0.8767, 0.9282] | **0.5916** [0.5482, 0.6332] |
| `abstracts` (`n = 125`) | 0.9520 [0.9038, 0.9891] | 0.6128 [0.5137, 0.7069] | 0.4889 [0.4125, 0.5662] |
| `books` (`n = 132`) | 0.9160 [0.8593, 0.9648] | 0.9121 [0.8529, 0.9638] | 0.6882 [0.5911, 0.7825] |
| `news` (`n = 122`) | 0.9736 [0.9380, 0.9990] | 0.9894 [0.9709, 1.0000] | 0.6936 [0.5926, 0.7919] |
| `reddit` (`n = 119`) | 0.8831 [0.8127, 0.9477] | 0.8508 [0.7451, 0.9393] | 0.6393 [0.5120, 0.7487] |
| `reviews` (`n = 94`) | 0.8665 [0.7892, 0.9322] | 0.8803 [0.8110, 0.9396] | 0.4122 [0.2887, 0.5315] |
| `wiki` (`n = 126`) | 0.9852 [0.9585, 1.0000] | 0.9867 [0.9605, 1.0000] | 0.6308 [0.5137, 0.7421] |

- **Top standardized weights (`all_train_test`):**
  - *Raw text:* `double_newline_count` (`+5.8930`), `trailing_whitespace_lines` (`-0.9933`), `newline_count` (`-0.6115`), `non_ascii_ratio` (`+0.5583`).
  - *Default `clean_hygiene()` (`\n\n` preserved):* `newline_density` (`+2.2120`), `non_ascii_ratio` (`-1.2668`), `newline_count` (`+0.6940`), `double_newline_count` (`+0.6940`).
  - *`clean_hygiene(collapse_newlines=True)`:* `space_before_punct_count` (`-0.5891`), `non_ascii_ratio` (`-0.4095`), `curly_quote_share` (`-0.2381`).
- **Takeaway:** Default single-newline unwrapping cuts the `abstracts` shortcut by `-0.3392 [-0.4223, -0.2578]` (`0.9520 -> 0.6128`), yet leaves overall formatting AUROC at `0.9034` (`news` `0.9894`, `wiki` `0.9867`) because RAID human prose carries almost no `\n\n` breaks (`0.058` mean vs `3.725` for AI; `0.0067` vs `3.282` on clean-only `attack == "none"`, where raw `abstracts` hits `1.0000` and overall raw is `0.9252 -> 0.8973 -> 0.5994`). Collapsing `\n\n` drops formatting-only AUROC by `-0.3444 [-0.3877, -0.3032]` to `0.5916` (chance on `abstracts` and `reviews`). Supervised classifiers trained on RAID must therefore normalize with `collapse_newlines=True`.

### 7. Conformal calibration, cross-family agreement, and OOD/length ablations (`calibrate.py`, `eval_calibration.py`, `results/calibration_ablations.json`)

> **Post-selection (not a valid held-out estimate).** Every `locked_ood_test` number in this section (and in its three tables) comes from v0.7.0, where the locked split was also used to choose the combination rule, conformal mode, zero-shot family, and OOD gate. The held-out numbers are in section 0, produced by the selection protocol (`docs/ad16_calibration_spec.md` section 5). Temperature scaling below changes NLL/ECE only: it is monotone, so it never changes a conformal p-value.

Evaluated the frozen `AD-16` calibration spec (`docs/ad16_calibration_spec.md`) across all `8,125` `AD-14` documents (`4,200` `calibration_pool.jsonl` + `3,925` `raid_expanded.jsonl`) pairing `Qwen2.5-0.5B` zero-shot scores (`data/v1_zeroshot_0.5b_scores.parquet`) with a fresh clean `distilroberta-base` stand-in trained strictly on `raid_expanded` clean `train` (`1,558` rows, `collapse_newlines=True`, saved to `models/distilroberta_v1_clean/`). Temperature scaling (`T = 1.55514`, fit on clean `val_cal`, `n = 502`) reduced `test_clean` NLL from `0.2267` to `0.1976`. On raw scores with `collapse_newlines=True`, `distilroberta_v1_clean` reached `0.9856 [0.9737, 0.9946]` AUROC on `test_clean` (vs `0.8235 [0.7852, 0.8586]` for Binoculars; `0.8978 [0.8667, 0.9256]` for `lastde_inst`), `0.9938 [0.9833, 0.9997]` on non-paraphrase attacks (vs `0.8289 [0.7712, 0.8813]`), and `0.9352 [0.9021, 0.9638]` on domain-matched paraphrases (`abstracts + reviews`, `n = 307`; vs `0.8553 [0.8047, 0.9021]`). All conformal pools and partial-Mahalanobis OOD thresholds (`drop_top_k = 5`, `n_components = 64`, `GroupKFold` 99th-percentile OOF) were frozen strictly on `>= 150`-word `cal` docs (`academic_stem = 749`, `student_l2 = 976`, `general = 900`), with `alpha_short = 0.002` on `150-299` words, `alpha_ai = 0.005` on `300+` words, `p_E = None` in v1, and no AI-cliché word lists.

| Conformal mode (cross-family Binoculars + RoBERTa) | `academic_stem` OOD `>=150w` FPR | `student_l2` OOD `>=150w` FPR | `general` OOD `>=150w` FPR | Clean AI recall `>=150w` (95% CI) | Clean AI `150-299w` | Clean AI `300+w` | Matched paraphrase AI recall `>=150w` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `global_raw` | 0.00% (0/307, CP95 0.97%) | 0.00% (0/389, CP95 0.77%) | 0.00% (0/360, CP95 0.83%) | 22.67% [16.47%, 29.07%] | 16.16% (16/99) | 30.67% (23/75) | 18.87% [10.34%, 27.78%] |
| `stratum_raw` | 0.00% (0/307, CP95 0.97%) | 0.00% (0/389, CP95 0.77%) | 0.00% (0/360, CP95 0.83%) | **31.40%** [25.73%, 36.75%] | **26.26%** (26/99) | 37.33% (28/75) | 15.09% [5.88%, 25.93%] |
| `stratum_covariate` | 0.00% (0/307, CP95 0.97%) | 0.00% (0/389, CP95 0.77%) | 0.00% (0/360, CP95 0.83%) | 20.35% [14.79%, 26.49%] | 0.00% (0/99) | **46.67%** (35/75) | **22.64%** [13.73%, 32.08%] |

#### Combination rules and zero-shot families (`stratum_covariate`, `results/calibration_ablations.json`)

| Strategy | All 3 OOD `<=1%` CP95 | `academic_stem` OOD `>=150w` FPR | `student_l2` OOD `>=150w` FPR | `general` OOD `>=150w` FPR | Clean AI recall `>=150w` (95% CI) | Matched paraphrase AI recall `>=150w` (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| `zero_shot_only_a005` | FAIL | 0.33% (1/307, CP95 1.54%) | 0.77% (3/389, CP95 1.98%) | 0.00% (0/360, CP95 0.83%) | 44.77% [38.92%, 50.84%] | 67.92% [55.76%, 80.00%] |
| `roberta_only_a005` | FAIL | 0.65% (2/307, CP95 2.04%) | 0.00% (0/389, CP95 0.77%) | 0.28% (1/360, CP95 1.31%) | 42.44% [34.10%, 51.56%] | 28.30% [17.31%, 40.00%] |
| `score_avg_zscore_a005` | FAIL | 0.00% (0/307, CP95 0.97%) | 0.51% (2/389, CP95 1.61%) | 0.00% (0/360, CP95 0.83%) | 47.67% [40.00%, 55.25%] | 62.26% [48.00%, 75.93%] |
| `score_avg_prob_a005` | FAIL | 0.33% (1/307, CP95 1.54%) | 0.00% (0/389, CP95 0.77%) | 0.28% (1/360, CP95 1.31%) | 34.88% [27.12%, 43.37%] | 35.85% [22.92%, 49.06%] |
| `cross_family_binoculars_and_roberta` | **PASS** | **0.00%** (0/307, CP95 0.97%) | **0.00%** (0/389, CP95 0.77%) | **0.00%** (0/360, CP95 0.83%) | 20.35% [14.79%, 26.49%] | 22.64% [13.73%, 32.08%] |
| `cross_family_fast_detect_pair_and_roberta` | **PASS** | **0.00%** (0/307, CP95 0.97%) | **0.00%** (0/389, CP95 0.77%) | **0.00%** (0/360, CP95 0.83%) | 18.02% [12.92%, 23.53%] | 22.64% [13.73%, 32.08%] |
| `cross_family_fast_detect_inst_and_roberta` | **PASS** | **0.00%** (0/307, CP95 0.97%) | **0.00%** (0/389, CP95 0.77%) | **0.00%** (0/360, CP95 0.83%) | 19.77% [14.20%, 25.47%] | **28.30%** [17.31%, 40.00%] |
| `cross_family_lastde_inst_and_roberta` | **PASS** | **0.00%** (0/307, CP95 0.97%) | **0.00%** (0/389, CP95 0.77%) | **0.00%** (0/360, CP95 0.83%) | **27.91%** [20.45%, 36.11%] | 0.00% [0.00%, 0.00%] |

#### Partial-Mahalanobis OOD gate: frozen pretrained vs fine-tuned embeddings (`results/calibration_ablations.json`)

| OOD gate configuration | Locked OOD `>=150w` flagged | Test clean human `>=150w` flagged | Test clean AI `>=150w` flagged | Clean AI recall `>=150w` (95% CI) | Test clean human FP |
|---|---:|---:|---:|---:|---:|
| Pretrained partial (`drop_top_k=5`, v1) | 9 / 1,056 | 1.58% (4/253) | **1.15%** (2/174) | **20.35%** [14.79%, 26.49%] | 0 / 298 |
| Pretrained full (`drop_top_k=0`) | 9 / 1,056 | 1.98% (5/253) | 1.15% (2/174) | 20.35% [14.79%, 26.49%] | 0 / 298 |
| Fine-tuned partial (`drop_top_k=5`, diagnostic) | 12 / 1,056 | 1.58% (4/253) | 42.53% (74/174) | 12.21% [7.59%, 17.44%] | 0 / 298 |
| No OOD gate | 0 / 1,056 | - | - | 20.35% [14.79%, 26.49%] | 0 / 298 |

- **Cross-family agreement is the only combination rule that clears all three ship gates:** single-family detectors and both score-averaging rules fail the `<= 1.0%` CP95 upper bound on at least one locked OOD stratum (`zero_shot_only_a005` hits `3/389` on `student_l2`, CP95 `1.98%`; `roberta_only_a005` hits `2/307` on `academic_stem`, CP95 `2.04%`, and `1/360` on `general`, CP95 `1.31%`; `score_avg_zscore_a005` hits `2/389` on `student_l2`; `score_avg_prob_a005` hits `1/307` and `1/360`). Requiring both independent families to clear their conformal thresholds produces `0 / 1,056` false positives across all three locked OOD strata (`0.97%`, `0.77%`, `0.83%` CP95), `0 / 298` on clean RAID humans (`1.00%` CP95), and `0 / 205` on domain-matched paraphrased humans, trading recall (`-24.42 pp` vs `zero_shot_only_a005`, `-14.53 pp` vs `score_avg_prob_a005`) for bounded human FPR.
- **Why `stratum_covariate` beats `stratum_raw` on `300+` words yet scores `0/99` on `150-299` words:** on `300+` words (`alpha_ai = 0.005`), length standardization raises clean AI recall (`46.67%` vs `37.33%` for `stratum_raw` and `30.67%` for `global_raw`) and domain-matched paraphrase recall (`22.64%` vs `15.09%`). On `150-299` words (`alpha_short = 0.002`, requiring `k = 0`), OLS log-scale standardization on `distilroberta_v1_clean`'s skewed human logit tail turns one isolated long-text human outlier (`+5.59` raw) into a `+9.045` residual (`+10.417` in `academic_stem`), which exceeds the classifier's AI logit ceiling (`max +6.85`) when divided by short-text `sigma_hat`. Overall `>= 150w` clean recall is therefore `-11.05 pp [-17.16, -4.94]` below `stratum_raw` (`31.40%`). That points to applying length standardization only to continuous zero-shot scores or switching to quantile scale estimation in v2.
- **Zero-shot family choice matters under paraphrasing:** pairing `lastde_inst` with `distilroberta_v1_clean` raises clean `>= 150w` recall by `+7.56 pp [+2.42, +12.88]` over Binoculars (`27.91%` vs `20.35%`) while keeping `0/1,056` OOD FPs, but collapses to `0/53` (`0.00%`) on domain-matched paraphrases, whereas Binoculars (`22.64%`) and `fast_detect_inst` (`28.30%`) retain paraphrase recall. Per-domain paraphrase recall for `binoculars + roberta` spans `news` `30.43%` (`7/23`), `reviews` `25.00%` (`8/32`), `abstracts` `19.05%` (`4/21`), `books` `6.67%` (`2/30`), `wiki` `5.88%` (`3/51`), and `reddit` `2.13%` (`1/47`).
- **Frozen pretrained embeddings are mandatory for human-only Mahalanobis OOD gates:** fitting `PartialMahalanobisOOD` on frozen pretrained `distilroberta-base` flags `0.65%` (`2/307`), `0.26%` (`1/389`), and `1.67%` (`6/360`) in-stratum on locked OOD while catching `100.0%` of `student_l2` and `92.2%` of `general` when evaluated against `academic_stem`, and flags only `1.15%` (`2/174`) of clean AI texts (zero AI recall loss). Using the fine-tuned classifier's hidden states instead treats AI-ness as an unfamiliar genre, flagging `42.53%` (`74/174`; `90.7%` of AI `books`) as OOD and cutting clean AI recall from `20.35%` to `12.21%`.
- **ELLIPSE proficiency bands (`student_l2` `>= 150w`, `n = 389`):** all three proficiency bands record `0` false positives (`low_1.5_2.5`: `0/102`, CP95 `2.89%`, `16.67%` abstention; `mid_3.0`: `0/131`, CP95 `2.26%`, `25.19%` abstention; `high_3.5_5.0`: `0/156`, CP95 `1.90%`, `46.15%` abstention). Lower-proficiency L2 writers had the highest `No strong AI signal` rate (`83.33%`) rather than higher false accusations.

## Repository layout

| File | Purpose |
|---|---|
| `fetch_raid.py` | Pulls the pinned balanced RAID sample via Hugging Face `datasets-server` into `data/raid_sample.jsonl` |
| `baseline_ppl.py` | Baseline 1: GPT-2 perplexity, burstiness, and log-rank + logistic regression |
| `baseline_binoculars.py` | Baseline 2: zero-shot Binoculars (`Qwen2.5-0.5B` base / instruct pair) |
| `train_roberta.py` | Baseline 3: fine-tuned `distilroberta-base` classifier with paraphrase source-leak guard |
| `eval_pre2022_human.py` | Pinned pre-2022 human academic OOD false-positive audit and 78-column newline shortcut ablation |
| `hygiene.py` | Strictly defensive deterministic unicode, bidi, NFKC, homoglyph, and whitespace hygiene module |
| `eval_hygiene_ablation.py` | Clean-human false-alert check and SilverSpeak-style homoglyph / zero-width ablation harness |
| `zeroshot.py` | Unified zero-shot scoring (Binoculars, analytic Fast-DetectGPT, and mean-centered Lastde MDE) |
| `eval_zeroshot_scaling.py` | Leak-free `0.5b` / `1.5b` zero-shot scaling evaluation with atomic checkpoints and Clopper-Pearson bounds |
| `build_calibration_pool.py` | Pinned expanded 6-domain RAID + `4,200`-doc human calibration pool builder with MinHash LSH dedup and manifest |
| `eval_validity_audit.py` | Cached-score paired group bootstrap CIs, per-domain paraphrase audit, and formatting-only shortcut probe |
| `calibrate.py` | AD-16 calibration core: support gate, temperature scaling, log-length standardizer, 3-stratum Mondrian conformal p-values, partial-Mahalanobis OOD gate, and 4-output decision rules |
| `eval_calibration.py` | AD-16 / AD-39 runner: checkpointed `0.5b`/`1.5b` zero-shot scoring, clean `DistilRoBERTa` (`collapse_newlines=True`), frozen pretrained OOD embeddings, 5 (post-selection) calibration ablations, and the `cal_fit` / `select` selection protocol with wrong-genre and Gemini evals |
| `build_locked_v2.py` | Builds the once-only `locked_v2` human test set (pinned sources, hygiene, MinHash dedup against every earlier split, manifest) |
| `generate_ai_eval.py` | Checkpointed Gemini test-set generator (held-out ELLIPSE essays, ELL-style essays, academic abstracts, and AI-polished human essays) with per-row model/prompt/temperature/date |
| `docs/ad16_calibration_spec.md` | Frozen AD-16 v1 calibration spec (`<= 1%` target, three `>= 150`-word Mondrian cells, length covariate, paraphrase rule) |
| `tests/` | Unit tests for pre-2022 filtering, unicode hygiene, zero-shot scoring, calibration pool, validity audit, conformal calibration, and README/reproducibility checks (`unittest`) |
| `results/` | Committed JSON outputs from every verified experiment run |

Large caches (`data/`) and trained weights (`models/`) are gitignored and regenerated by the scripts.

## Setup and quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Experiments were run on an Apple Silicon Mac (16 GB unified memory, PyTorch MPS).

```bash
uv sync

# Run unit tests (includes README-vs-JSON and pinned-revision checks)
uv run python -m unittest discover -s tests -v

# Reproduce data + baselines
uv run python fetch_raid.py
uv run python baseline_ppl.py
uv run python baseline_binoculars.py
uv run python train_roberta.py

# Reproduce pre-2022 human OOD audit, hygiene ablation, zero-shot scaling, calibration pool, validity audit, and AD-16/AD-39 calibration
uv run python eval_pre2022_human.py
uv run python eval_hygiene_ablation.py
uv run python eval_zeroshot_scaling.py --scales 0.5b 1.5b
uv run python build_calibration_pool.py
uv run python eval_validity_audit.py
uv run python eval_calibration.py --scale 0.5b
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` only to regenerate the Gemini test set (never commit `.env`); without a key `generate_ai_eval.py` exits without writing anything:

```bash
uv run python generate_ai_eval.py   # checkpointed and resumable; writes data/ai_eval_gemini.jsonl
uv run python eval_calibration.py --scale 0.5b   # rerun to score it
```

## Roadmap

1. **v1 (trustworthy FPR, local):** scale zero-shot Binoculars (`Qwen2.5-1.5B`) alongside analytic Fast-DetectGPT and Lastde++ from the same forward passes; build a `>= 1,000`-document human calibration pool per genre stratum with `GroupShuffleSplit(groups=source_id)` and near-duplicate checks; close statistical validity gaps (CIs, formatting probe, pinned revisions, AD-16 spec); add Mondrian split-conformal p-values, cross-family agreement, length/OOD abstention, and L2 essay checks (`ELLIPSE` + eval-only `PELIC`).
2. **v2 (clean supervised training, Colab):** mirror-prompted pre-2022 academic pairs with formatting stripped (`collapse_newlines=True`) on both sides; 3-round hard-negative mining; DeBERTa-v3-base vs ModernBERT-base (8k context) vs DistilRoBERTa on non-paraphrase RAID attacks (paraphrase held out); leave-one-model-out and frontier 2025-26 test sets; graded EditLens-style edit-degree head for a four-state output (`AI-generated`, `AI-edited / paraphrased`, `No strong AI signal`, `Inconclusive`).
3. **v3 and web app:** short/mixed document tests, open-model watermark comparison track, and a public web app with clickable signal explanations and zero-storage privacy.
   - **The web app asks the user to pick the genre** (`academic_stem`, `student_l2`, or `general`); there is no automatic genre router, and `results/calibration_selection.json` (`wrong_genre`) reports what happens when the wrong genre is picked.
   - **Passage highlighting (full-length papers):** score overlapping ~3-sentence windows with both detector families, merge adjacent windows into passages, flag style-shift boundaries, and color a passage only when it clears its own window-level conformal threshold (separately calibrated and FPR-tested on human documents); uncertain passages stay `Inconclusive`, and individual words are never highlighted.
   - **Flagged-student report:** for writers flagged by another detector, show this detector's verdict and the per-genre CP95 FPR bound, explain known false-positive causes from our findings (low-perplexity technical prose, L2 writing patterns, formatting artifacts, post-2022 "AI words" present in pre-2022 human text), and export a one-page report with authorship-evidence tips (version history, drafts, notes). It never rewrites text or offers evasion.

## Known limitations

- **Minimum length (150 words):** texts shorter than 150 words have high likelihood variance and trigger automatic abstention (`Insufficient text`) rather than forced binary labels. Longer texts and full papers are supported (up to 8,192 tokens in a single pass with ModernBERT-base, plus sliding windows for longer papers).
- **v1 FPR certification ceiling (`<= 1.0%`):** current locked OOD splits (`307`–`389` active `>= 150`-word docs per stratum) can certify `<= 1.0%` at 0 FP; certifying `<= 0.5%` requires expanding the OOD splits to `>= 598` active docs per stratum in v2.
- **Adaptive RL paraphrasers:** RL paraphrasers trained directly against multi-detector reward ensembles (for example, StealthRL, 2026) can transfer across held-out families and severely reduce recall. This detector targets unedited outputs and standard paraphrasers, not adaptive RL adversaries.
- **Watermarks:** watermark detection applies only to open models where the key is known; outputs from commercial chatbots cannot be watermark-verified without the provider's key.
