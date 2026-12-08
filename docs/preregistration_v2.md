# Pre-registration v2: one-time scoring of `locked_v2`

Status: **frozen 2026-12-08, before any detector has scored `data/locked_v2.jsonl`.** Nothing below may change after the first `locked_v2` score exists. If something has to change, write a v3 with a new, unseen test set.

## 1. Why v2

The v0.8.0 selection protocol (`docs/ad16_calibration_spec.md` section 5) chose `fisher / lastde_inst / covariate_ols` on `select` + `val_cal`. Its one locked run flagged 1 human per stratum on `locked_ood_test` (CP95 `1.54%`, `1.21%`, `1.31%`), so it failed the per-stratum `CP95 <= 1.0%` ship gate. That split has now been looked at, and a fix tuned after seeing it would be fit to it. **`locked_ood_test` is retired as burned:** it stays in `calibration_pool.jsonl` and in the v0.8.0 results for the record, but it no longer counts as a held-out test for any later configuration.

## 2. Final configuration

- Configuration: `fisher|lastde_inst|covariate_ols` (Qwen2.5-0.5B `lastde_inst` + `distilroberta_v1_clean` logit margin; both length-standardized with the OLS `log(word_count)` location-scale model; one full-conformal Fisher `p_comb` per stratum; frozen pretrained partial-Mahalanobis OOD gate, `drop_top_k = 5`).
- **Confirmation:** Confirmed by Meinard Ga, 2026-12-08: fisher | lastde_inst + distilroberta_v1_clean | covariate_ols | refit on full >=150w cal (749/976/900) | alpha_ai = alpha_short = 0.0015 | locked_v2 scored once. The `locked_v2` resize (660 / 547 / 650) was accepted at the same time.
- Refit: standardizers, Fisher pairs, and the OOD gate are refit once on the **full `>= 150`-word `cal` pool** (`cal_fit` + `select`: `academic_stem` 749, `student_l2` 976, `general` 900). No parameter is tuned after the refit.
- Verdict rule (`calibrate.decide_verdict`): `AI-generated` iff `p_comb <= alpha_ai` (`alpha_short` on 150-299 words) and the OOD gate passes; `No strong AI signal` only if each family's p `> 0.20`; edit support uses the per-family ps; everything else is `Inconclusive`. The user picks the genre (no router).

## 3. Test set

`data/locked_v2.jsonl` (built by `build_locked_v2.py`, manifest `results/locked_v2_manifest.json`), 1,857 human docs, all `>= 150` words, disjoint by id and by MinHash near-duplicate check from `calibration_pool`, `raid_expanded`, legacy RAID samples, RAID raw candidates, and `pre2022_human`.

- SHA-256 `data/locked_v2.jsonl`: `5e45f1c85f3ac397ee6ff8db2694e99e0f05b5ba9c10d128c8cf2df0e0d0637c`
- SHA-256 `build_locked_v2.py`: `572b4ea3a08fae3e20057e91861d9551f426ce88952320c68c2a1c7c215bfb95`

| Stratum | n | Sources (license, pinned revision in the manifest) |
|---|---:|---|
| `academic_stem` | 660 | PubMedQA `pqa_unlabeled` (MIT) 330; arXiv 2017-2021 abstracts (CC0) 330, 33 per year x CS / non-CS |
| `student_l2` | 547 | ELLIPSE (CC-BY-4.0), unused essays on prompts never in `cal` (the 11 retired `locked_ood_test` prompts; 9 still had unused essays) |
| `general` | 650 | 130 each: PG-19 mid-book passages (public-domain books), Wikipedia 2022-03-01 leads (CC-BY-SA-3.0 / GFDL), CNN articles from CNN/DailyMail (Apache-2.0 card), Reddit posts from OpenAI TL;DR (CC-BY-4.0), Amazon polarity reviews (Apache-2.0 card) |

The `student_l2` essays come from the 11 prompts of the retired `locked_ood_test`, but they are different essays (no id or near-duplicate overlap). CNN and Amazon texts are used for evaluation only and are never redistributed: `data/` stays gitignored, and only ids, counts, and aggregate results are published.

`general` is a deliberate shift away from RAID's own human text (same five domains, different sources). The `academic_stem` and `general` sizes were raised from 600 to 660 / 650 before any scoring, using only the power calculation in section 4 (`n >= 628` lets 2 false positives pass the gate). `student_l2` cannot grow: no other unused ELLIPSE essays exist on non-`cal` prompts.

## 4. Alpha (chosen without `locked_v2` scores)

Inputs: `select` + `val_cal` results, the full-cal refit scored on `val_cal` (RAID, `>= 150` words), and the `locked_v2` row counts. `results/preregistration_v2_alpha.json` holds the full table (`eval_calibration.py --prereg-v2`).

`P(pass)` = probability that a stratum passes `CP95 <= 1.0%` when its false positives follow `Binomial(n, alpha)`, i.e. if the true FPR equals alpha. `k_max` is the most false positives that still pass at that n (`k_max = 2` at 660 / 650, `1` at 547). Each candidate is `>= 1 / (n_cal + 1)` in every stratum (`1/750 = 0.00133` is the largest), so `k = 0` p-values can reach it. `alpha_short = min(alpha_ai, 0.002)`.

| `alpha_ai` | P(pass) `academic_stem` (n 660) | P(pass) `student_l2` (n 547) | P(pass) `general` (n 650) | `val_cal` AI recall, full-cal refit | `val_cal` humans flagged | `select`-era `select` FP / `val_cal` recall | Eligible |
|---:|---:|---:|---:|---:|---:|---|:---:|
| 0.0015 | 0.922 | 0.802 | 0.924 | 64.15% | 0 / 281 | 0 / 884, 0.00% (below `1/(n_cal_fit+1)`) | yes |
| 0.002 | 0.853 | 0.701 | 0.857 | 64.15% | 0 / 281 | 0 / 884, 65.28% | no |
| 0.003 | 0.682 | 0.512 | 0.690 | 64.15% | 0 / 281 | 0 / 884, 65.28% | no |
| 0.005 | 0.359 | 0.242 | 0.369 | 65.28% | 0 / 281 | 0 / 884, 65.66% | no |

Rule: among alphas with `P(pass) >= 0.80` in every stratum, take the highest `val_cal` recall (ties to the smaller alpha). **Chosen: `alpha_ai = 0.0015`, `alpha_short = 0.0015`.** Only `0.0015` is eligible, and the `student_l2` power (`0.802`) barely clears the bar. Its full-cal `val_cal` recall equals `0.002`'s, so the stricter alpha costs no measured recall.

## 5. Pass / fail rule

The configuration **ships** only if every stratum passes on `locked_v2`: human FPR one-sided Clopper-Pearson 95% upper bound `<= 1.0%` (at most 2 FPs at n 660 / 650, at most 1 at n 547). Any stratum above `1.0%` means **fail**; the failure is reported as is, and no threshold, alpha, config, or subset is changed to rescue it. Joint confidence across the three strata is `>= 85%` (Bonferroni; `~86%` if strata independent); the Bonferroni column (`1 - 0.05/3` per stratum) is reported alongside.

## 6. Numbers to report (all of them, whatever the outcome)

1. Per stratum on `locked_v2`: `k / n` flagged humans, FPR, CP95 upper, Bonferroni 3-strata upper, pass/fail; also by length bin (150-299, 300+) and by source/domain.
2. Verdict mix per stratum: `AI-generated`, `Inconclusive`, `No strong AI signal`, OOD abstentions.
3. Pooled over strata: `k / 1,857`, FPR, CP95.
4. Wrong-genre matrix on `locked_v2` humans (each doc scored under all three genres).
5. Recall on the AI sets already scored, refit config at the chosen alpha: RAID `test` clean (bootstrap 95% CI), `paraphrase_test` (matched and per domain), non-paraphrase attacks, Gemini cells. These are secondary; recall does not affect the pass/fail call.

## 7. Once only

`locked_v2` is scored once, with the configuration and alpha above, by one run that writes its results to a new JSON. A crashed run may be rerun with identical code and inputs; anything else counts as a new analysis and needs a new pre-registration and a new test set.

## 8. Freeze record

SHA-256 of this file (computed with this section's hash line removed, before scoring): recorded in `results/locked_v2_eval.json` as `preregistration_sha256` and below.

`eca7c07f9bc2c851e53f0d920ba8a40f3da25f52521e0ed16a3d68a923474277` (verify: drop the last two lines, the blank one and this one, then run `shasum -a 256` on the file)
