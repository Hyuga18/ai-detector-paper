# AD-16 Calibration Specification (v1)

Frozen before implementing `AD-16` / `AD-39` so every false-positive-rate (FPR) claim in the paper and planned web app is backed by a sample large enough to prove it under a one-sided 95% Clopper-Pearson upper bound.

---

## 1. FPR Target and OOD Split Capacity (Decision 1B)

- **v1 target:** **human FPR <= 1.0% per calibrated stratum** on scored documents (`>= 150` words), proven by the exact one-sided 95% Clopper-Pearson upper bound (`CP95 <= 1.0%`, requiring `n >= 299` at 0 FP, `n >= 473` at 1 FP, and `n >= 628` at 2 FP).
- **Ship gate:** a stratum ships in the public web app only if its locked `>= 150`-word OOD evaluation achieves `CP95 <= 1.0%`; otherwise that stratum returns `Inconclusive`.
- **Why v1 states `<= 1.0%` instead of `<= 0.5%`:** proving `<= 0.5%` requires `n >= 598` at 0 FP (`947` at 1 FP, `1,258` at 2 FP) on active `>= 150`-word OOD documents. Auditing `data/v1_sources/` under the exact license, MinHash (`J >= 0.50`), grouping (`source_id` / prompt), and zero-overlap rules of `build_calibration_pool.py` (leaving `data/raid_expanded.jsonl` untouched) shows:

| Stratum | Current `locked_ood_test` (`all` / `>=150w`) | Extra in `data/v1_sources/` (`all` / `>=150w`) | Resulting max `n` (`all` / `>=150w`) | CP95 @ 0 FP (`all` / `>=150w`) | CP95 @ 1 FP (`all` / `>=150w`) | CP95 @ 2 FP (`all` / `>=150w`) |
|---|---:|---:|---:|---:|---:|---:|
| `academic_stem` (balanced 50/50 PubMed+arXiv, equal yr×dom) | 400 / 307 | +200 / +166 | 600 / 473 | 0.50% / 0.63% | 0.79% / 1.00% | 1.05% / 1.33% |
| `academic_stem` (unbalanced max dedup) | 400 / 307 | +250 / +176 | 650 / 483 | 0.46% / 0.62% | 0.73% / 0.98% | 0.97% / 1.30% |
| `student_l2` (ELLIPSE, same 11 held-out OOD prompts) | 400 / 389 | +549 / +547 | 949 / 936 | 0.32% / 0.32% | 0.50% / 0.51% | 0.66% / 0.67% |
| `general` (RAID clean human, disjoint from `raid_expanded`) | 400 / 360 | 0 / 0 | 400 / 360 | 0.75% / 0.83% | 1.18% / 1.31% | 1.57% / 1.74% |

Because `general` has `0` unused human `source_id`s in `data/v1_sources/` disjoint from `raid_expanded.jsonl` (all `540` per domain are accounted for: `280` in `calibration_pool`, `253–260` in `raid_expanded`, and `8` dropped by `min_words` or dedup), v1 keeps the locked OOD splits unchanged (`n = 400` total; `307 / 389 / 360` at `>= 150` words, all clearing `n >= 299` for `CP95 <= 1.0%` at 0 FP) and defers any `<= 0.5%` certification to a v2 pool expansion.

---

## 2. Mondrian Calibration Cells and Length Covariate (Decision 2A)

Texts shorter than `150` words abstain before scoring (`Insufficient text`). Keeping `under_150` rows inside the conformal calibration pool (`251` in `academic_stem`, `24` in `student_l2`, `100` in `general`) breaks exchangeability between calibration and scored inputs. Conversely, splitting each stratum into separate `(150_299, 300_plus)` cells leaves cells too small to prove even `<= 1.0%` (`academic_stem:300_plus` `n = 57`, `CP95 @0 FP = 5.12%`; `student_l2:150_299` `n = 280`, `1.06%`; `general:300_plus` `n = 292`, `1.02%`).

Therefore, `AD-16` calibrates strictly on **`>= 150`-word** documents in `data/calibration_pool.jsonl` (`split == "cal"`) using **three stratum-level Mondrian cells**:

| Mondrian Cell (`cal`, `>= 150`w only) | `n_cal` | Min `p = 1/(n+1)` | CP95 @ 0 FP | CP95 @ 1 FP | CP95 @ 2 FP |
|---|---:|---:|---:|---:|---:|
| `academic_stem` (`>= 150`w) | 749 | 0.00133 | 0.40% (0.399%) | 0.63% | 0.84% |
| `student_l2` (`>= 150`w) | 976 | 0.00102 | 0.31% (0.306%) | 0.49% | 0.64% |
| `general` (`>= 150`w) | 900 | 0.00111 | 0.33% (0.332%) | 0.53% | 0.70% |

### Handling Length Without Splitting Conformal Sample Size

1. **Pre-scoring length gate:**
   - `< 150` words -> `Insufficient text` (no score displayed).
   - `150–299` words -> strict per-family threshold `alpha_short = 0.002` (reachable at `k = 0` on all three cells, since `1 / (749 + 1) = 0.00133 <= 0.002`; `0.001` is mathematically unreachable on `n < 999`).
   - `300+` words -> `alpha_ai = 0.005` per family.
2. **Length as a continuous covariate (Option 2A):**
   - Inside each stratum `s` and detector family `f`, fit a linear location-scale transform strictly on the stratum's `>= 150`-word `cal` split against `u = log(word_count)`:
     - Mean model `mu_hat(u) = a_0 + a_1 * u` (ordinary least squares on `cal`).
     - Scale model `log(sigma_hat(u)) = b_0 + b_1 * u` (fit on smoothed/floored `log(|s_f - mu_hat(u)| + eps)` on `cal`, clamped to a positive floor).
     - Standardized nonconformity score `r_f(x) = (s_f(x) - mu_hat(log w)) / sigma_hat(log w)`.
   - Compute exact split-conformal p-values on the stratum's standardized calibration residuals:
     `p_f(x) = (1 + #{i in cal_s : r_f(x_i) >= r_f(x)}) / (n_s + 1)`.
   - `AD-39` ablations directly compare Option 2A (length-standardized covariate) against Option 2B (raw-score stratum Mondrian on the same three cells `n = 749, 976, 900`) and against global calibration (`n = 2,625`).

---

## 3. Pipeline Order, Gates, and Four-Output Verdict Rules

1. **Step 0 — Deterministic hygiene (`hygiene.clean_hygiene()`):** strips invisible/bidi/Unicode Tag chars, applies NFKC, maps TR39 homoglyphs on Latin-dominant tokens, unwraps single hard line breaks (preserving `\n\n`), and emits a separate integrity notice (`>= 3` anomalies or `>= 1` bidi override/isolate) without turning that notice into an AI verdict. Note from `results/formatting_probe.json`: RAID human prose has almost no `\n\n` breaks (`0.058` mean vs `3.725` AI), letting a formatting-only linear probe reach `0.9034` AUROC even after default hygiene, dropping to `0.5916` under `collapse_newlines=True`. Therefore, any supervised classifier trained on RAID in v1/v2 must normalize with `collapse_newlines=True` (or pair equalized paragraph structure) so it cannot cheat on `\n\n` breaks.
2. **Step 1 — Pre-scoring gates (evaluated on Step 0 cleaned text):**
   - Non-English or mostly code, math, tables, or bibliography -> `Not supported`.
   - `< 150` words -> `Insufficient text`.
   - Partial-Mahalanobis OOD gate (per-stratum PCA projecting out top-`k` domain components + Ledoit-Wolf shrinkage covariance + `GroupKFold` out-of-fold 99th-percentile conformal threshold fit strictly on `cal` `>= 150`w) -> `Inconclusive (unfamiliar genre)`.
3. **Step 2 — Post-hoc temperature scaling & conformal p-values:**
   - Fit temperature `T > 0` for the trained Transformer family (`p_T`) strictly on `raid_expanded` `val_cal` (`attack == "none"`).
   - Compute `p_Z` (zero-shot family) and `p_T` (clean trained Transformer family) via the three `>= 150`-word Mondrian cells above.
4. **Step 3 — Four-output cross-family decision rules:**
   - `150–299` words:
     - `AI-generated` if `p_Z <= 0.002` and `p_T <= 0.002`.
     - `No strong AI signal` if `p_Z > 0.20` and `p_T > 0.20`.
     - `Inconclusive` otherwise.
   - `300+` words:
     - `AI-generated` if `p_Z <= 0.005` and `p_T <= 0.005`.
     - `AI-edited / paraphrased` if `p_E is not None`, `p_E <= 0.005`, at least one of `p_Z <= 0.05` or `p_T <= 0.05`, and `AI-generated` is not met (`p_E` is `None` in v1 until `AD-47` trains the EditLens regressor in v2).
     - `No strong AI signal` if `p_Z > 0.20` and `p_T > 0.20` (never `"Human"`).
     - `Inconclusive` otherwise (including any cross-family disagreement).
   - Post-2022 AI-cliché vocabulary lists stay completely outside every decision rule.

---

## 4. Paraphrase Evaluation Protocol (Decision 3A)

In `data/raid_expanded.jsonl` (`split == "paraphrase_test"`, `n = 479`), human paraphrase rows exist only in `abstracts` (`117`) and `reviews` (`88`), while AI paraphrase rows span all 6 domains (`abstracts: 64`, `books: 31`, `news: 24`, `reddit: 60`, `reviews: 38`, `wiki: 57`).

To prevent domain shift from inflating or masking paraphrase AUROC when `raid_expanded.jsonl` is scored in `AD-16` / `AD-39`:
1. Never report an unadjusted 6-domain pooled paraphrase AUROC on `raid_expanded.jsonl`.
2. Always report **domain-matched paraphrase AUROC, AI recall, and human-flagged rate restricted to `abstracts + reviews`** (with paired `source_id`-grouped bootstrap 95% CIs).
3. Always report **per-domain AI recall** across all 6 domains (`abstracts`, `books`, `news`, `reddit`, `reviews`, `wiki`) and **per-domain AUROC** wherever both classes exist (`abstracts`, `reviews`).
