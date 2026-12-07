"""Unit tests for AD-16 calibration, Mondrian conformal p-values, OOD gate, and 4-output rules."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import calibrate as cal
import eval_calibration as ec
import zeroshot as zs


def _make_english_prose(n_words: int, *, include_cliches: bool = False) -> str:
    base = (
        "The researchers examined how seasonal rainfall patterns affect river flows across "
        "several rural watersheds during the late autumn months. In each region, field teams "
        "recorded daily water levels, compared them with historical station logs, and noted "
        "that soil moisture before a storm often mattered more than total precipitation alone. "
        "When the ground remained dry after a long summer, much of the early rain soaked into "
        "the upper hills before reaching the main valley channel. "
    )
    cliche_sentence = (
        "These pivotal findings delve into an intricate tapestry and leverage a meticulous, "
        "crucial approach that underscores invaluable insights. "
    )
    words = base.split()
    out: list[str] = []
    if include_cliches:
        out.extend(cliche_sentence.split())
    while len(out) < n_words:
        out.extend(words)
    return " ".join(out[:n_words])


class TestTemperatureScaling(unittest.TestCase):
    def test_fit_temperature_improves_overconfident_nll_and_preserves_ranking(self) -> None:
        rng = np.random.default_rng(7)
        true_z = rng.normal(0.0, 1.5, size=600)
        probs = 1.0 / (1.0 + np.exp(-true_z))
        y = (rng.random(600) < probs).astype(int)
        # Artificially sharpen logits by 4x (overconfident model -> optimal T ~ 4).
        overconfident_logits = true_z * 4.0

        t_hat = cal.fit_temperature(overconfident_logits, y)
        self.assertGreater(t_hat, 2.5)
        self.assertLess(t_hat, 6.0)

        p_raw = cal.scaled_probabilities(overconfident_logits, 1.0)
        p_cal = cal.scaled_probabilities(overconfident_logits, t_hat)
        nll_raw = cal.binary_nll(overconfident_logits, y, temperature=1.0)
        nll_cal = cal.binary_nll(overconfident_logits, y, temperature=t_hat)
        self.assertLess(nll_cal, nll_raw)
        self.assertLess(
            cal.expected_calibration_error(p_cal, y),
            cal.expected_calibration_error(p_raw, y),
        )
        # Strict monotonicity preserves exact pairwise ordering.
        order_raw = np.argsort(overconfident_logits)
        self.assertTrue(np.all(np.diff(p_cal[order_raw]) >= 0.0))

        # 2D [N, 2] logits must match 1D margin (logit_1 - logit_0).
        logits_2d = np.column_stack([-0.5 * overconfident_logits, 0.5 * overconfident_logits])
        self.assertAlmostEqual(cal.fit_temperature(logits_2d, y), t_hat, places=6)

    def test_fit_temperature_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            cal.fit_temperature(np.array([1.0, 2.0]), np.array([0, 0]))
        with self.assertRaises(ValueError):
            cal.fit_temperature(np.array([1.0, float("nan")]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            cal.fit_temperature(np.array([1.0, 2.0]), np.array([0, 2]))
        with self.assertRaises(ValueError):
            cal.scaled_probabilities(np.array([1.0]), temperature=0.0)


class TestLengthCovariateStandardizer(unittest.TestCase):
    def test_stabilizes_heteroskedastic_length_shifted_scores_and_clamps(self) -> None:
        rng = np.random.default_rng(13)
        n = 1200
        word_counts = rng.integers(150, 1201, size=n)
        u = np.log(word_counts.astype(np.float64))
        # Shorter docs have higher mean and ~2.8x wider noise than long docs.
        true_mu = 2.0 - 0.8 * u
        true_sigma = 10.0 / np.sqrt(word_counts.astype(np.float64))
        scores = true_mu + true_sigma * rng.normal(0.0, 1.0, size=n)

        std = cal.LengthCovariateStandardizer.fit(scores, word_counts)
        self.assertLess(std.a1, -0.5)
        self.assertLess(std.b1, -0.2)

        residuals = std.transform(scores, word_counts)
        short_mask = word_counts < 300
        long_mask = word_counts >= 600
        raw_ratio = float(np.std(scores[short_mask]) / np.std(scores[long_mask]))
        res_ratio = float(np.std(residuals[short_mask]) / np.std(residuals[long_mask]))
        self.assertGreater(raw_ratio, 1.6)
        self.assertLess(abs(res_ratio - 1.0), 0.25)
        self.assertLess(abs(float(np.mean(residuals[short_mask])) - float(np.mean(residuals[long_mask]))), 0.20)

        # Extreme out-of-range word counts clamp to calibration [u_min, u_max].
        mu_lo, sig_lo = std.predict_location_scale(20)
        mu_min, sig_min = std.predict_location_scale(int(word_counts.min()))
        self.assertAlmostEqual(mu_lo, mu_min, places=10)
        self.assertAlmostEqual(sig_lo, sig_min, places=10)

        mu_hi, sig_hi = std.predict_location_scale(50000)
        mu_max, sig_max = std.predict_location_scale(int(word_counts.max()))
        self.assertAlmostEqual(mu_hi, mu_max, places=10)
        self.assertAlmostEqual(sig_hi, sig_max, places=10)

        # Serialization roundtrip is exact.
        restored = cal.LengthCovariateStandardizer.from_dict(std.to_dict())
        self.assertAlmostEqual(restored.transform_one(1.23, 250), std.transform_one(1.23, 250), places=12)

    def test_handles_degenerate_constant_lengths_or_scores_and_rejects_bad_inputs(self) -> None:
        const_len = cal.LengthCovariateStandardizer.fit(np.array([1.0, 2.0, 3.0, 4.0]), [200, 200, 200, 200])
        self.assertEqual(const_len.a1, 0.0)
        self.assertEqual(const_len.b1, 0.0)
        self.assertTrue(np.isfinite(const_len.transform_one(2.5, 200)))

        const_score = cal.LengthCovariateStandardizer.fit(np.array([5.0, 5.0, 5.0]), [150, 250, 400])
        self.assertGreater(const_score.sigma_floor, 0.0)
        self.assertAlmostEqual(const_score.transform_one(5.0, 200), 0.0, places=12)

        with self.assertRaises(ValueError):
            cal.LengthCovariateStandardizer.fit(np.array([]), [])
        with self.assertRaises(ValueError):
            cal.LengthCovariateStandardizer.fit(np.array([1.0, 2.0]), [0, 200])
        with self.assertRaises(ValueError):
            cal.LengthCovariateStandardizer.fit(np.array([1.0, math.nan]), [200, 300])


class TestMondrianConformalCalibrator(unittest.TestCase):
    def test_exact_conformal_p_value_formula_and_ties(self) -> None:
        scores = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
        calib = cal.MondrianConformalCalibrator.from_records(
            scores=scores,
            strata=["general"] * 5,
            word_counts=[300] * 5,
        )
        # Above all 5 calibration scores: (1 + 0) / (5 + 1) = 1/6.
        r_hi = calib.p_value(5.0, stratum="general", word_count=300, mode="stratum_raw")
        self.assertAlmostEqual(r_hi.p_value, 1.0 / 6.0, places=12)
        self.assertEqual(r_hi.ge_count, 0)
        self.assertEqual(r_hi.n_cal, 5)

        # Tie at 2.0: 4 calibration scores >= 2.0 -> (1 + 4) / 6 = 5/6.
        r_tie = calib.p_value(2.0, stratum="general", word_count=300, mode="stratum_raw")
        self.assertAlmostEqual(r_tie.p_value, 5.0 / 6.0, places=12)
        self.assertEqual(r_tie.ge_count, 4)

        # Below all calibration scores: (1 + 5) / 6 = 1.0.
        r_lo = calib.p_value(0.5, stratum="general", word_count=300, mode="stratum_raw")
        self.assertAlmostEqual(r_lo.p_value, 1.0, places=12)

    def test_enforces_150_word_minimum_and_supports_all_four_modes(self) -> None:
        # Must reject < 150-word docs by default so under_150 rows never pollute calibration.
        with self.assertRaises(ValueError):
            cal.MondrianConformalCalibrator.from_records(
                scores=[0.1, 0.2, 0.3],
                strata=["academic_stem"] * 3,
                word_counts=[149, 200, 300],
            )

        rng = np.random.default_rng(13)
        # Spec cell sizes: academic_stem=749, student_l2=976, general=900.
        n_acad, n_ell, n_gen = 749, 976, 900
        wc_acad = rng.integers(150, 450, size=n_acad)
        wc_ell = rng.integers(150, 700, size=n_ell)
        wc_gen = rng.integers(150, 800, size=n_gen)

        # Academic has a strong negative length trend + wider variance on short texts.
        sc_acad = 1.5 - 0.5 * np.log(wc_acad) + (12.0 / np.sqrt(wc_acad)) * rng.normal(size=n_acad)
        sc_ell = rng.normal(0.5, 1.0, size=n_ell)
        sc_gen = rng.normal(-0.5, 1.0, size=n_gen)

        scores = np.concatenate([sc_acad, sc_ell, sc_gen])
        strata = ["academic_stem"] * n_acad + ["student_l2"] * n_ell + ["general"] * n_gen
        wcs = np.concatenate([wc_acad, wc_ell, wc_gen])

        calib = cal.MondrianConformalCalibrator.from_records(scores=scores, strata=strata, word_counts=wcs)

        # k = 0 clears alpha_short = 0.002 on all three strata (0.001 is unreachable on n < 999).
        for st, expected_n in (("academic_stem", 749), ("student_l2", 976), ("general", 900)):
            r_cov = calib.p_value(20.0, stratum=st, word_count=200, mode="stratum_covariate")
            r_raw = calib.p_value(20.0, stratum=st, word_count=200, mode="stratum_raw")
            self.assertEqual(r_cov.n_cal, expected_n)
            self.assertEqual(r_raw.n_cal, expected_n)
            self.assertAlmostEqual(r_cov.p_value, 1.0 / (expected_n + 1), places=12)
            self.assertLessEqual(r_cov.p_value, 0.002)
            self.assertGreater(r_cov.p_value, 0.001)

        # Global modes pool all 2,625 >= 150-word docs.
        r_graw = calib.p_value(20.0, mode="global_raw")
        r_gcov = calib.p_value(20.0, word_count=250, mode="global_covariate")
        self.assertEqual(r_graw.n_cal, n_acad + n_ell + n_gen)
        self.assertEqual(r_gcov.n_cal, n_acad + n_ell + n_gen)
        self.assertEqual(r_graw.bucket, "global_raw")
        self.assertEqual(r_gcov.bucket, "global_covariate")

        # Covariate standardization adjusts for length: same raw score on a 160w vs 420w academic
        # doc should yield a larger (less extreme) p-value on the shorter, higher-mean/higher-noise doc.
        p_short = calib.p_value(0.4, stratum="academic_stem", word_count=160, mode="stratum_covariate").p_value
        p_long = calib.p_value(0.4, stratum="academic_stem", word_count=420, mode="stratum_covariate").p_value
        self.assertGreater(p_short, p_long)

        # Inference works cleanly for < 150w queries (e.g. without-length-gate ablation) via clamping.
        r_under = calib.p_value(0.4, stratum="academic_stem", word_count=80, mode="stratum_covariate")
        self.assertTrue(0.0 < r_under.p_value <= 1.0)

        # Serialization roundtrip preserves exact p-values across all modes.
        restored = cal.MondrianConformalCalibrator.from_dict(calib.to_dict())
        for mode in ("stratum_covariate", "stratum_raw", "global_covariate", "global_raw"):
            self.assertEqual(
                calib.p_value(0.4, stratum="academic_stem", word_count=220, mode=mode),
                restored.p_value(0.4, stratum="academic_stem", word_count=220, mode=mode),
            )

    def test_conformal_rejects_invalid_queries(self) -> None:
        calib = cal.MondrianConformalCalibrator.from_records(
            scores=np.array([0.1, 0.2, 0.3]),
            strata=["general"] * 3,
            word_counts=[200, 250, 350],
        )
        with self.assertRaises(ValueError):
            calib.p_value(float("nan"), stratum="general", word_count=250)
        with self.assertRaises(ValueError):
            calib.p_value(0.2, stratum="unknown", word_count=250)
        with self.assertRaises(ValueError):
            calib.p_value(0.2, stratum="general", word_count=None, mode="stratum_covariate")
        with self.assertRaises(ValueError):
            calib.p_value(0.2, stratum="general", word_count=0, mode="stratum_covariate")
        with self.assertRaises(ValueError):
            calib.p_value(0.2, stratum="general", word_count=250, mode="bogus")  # type: ignore[arg-type]


class TestSupportAndPreScoringGates(unittest.TestCase):
    def test_accepts_clean_english_academic_and_student_prose(self) -> None:
        academic = (
            "A total of 129 patients underwent computed tomography (95% CI, 48.2-85.6%; p < 0.05). "
            "The mean age was 52.4 years (SD ± 5.4) and body mass index was 19.6 kg/m(2). "
            "In this retrospective cohort study, multivariate regression showed that delayed surgery "
            "did not worsen seven-year survival when compared with early intervention across both centers. "
            + _make_english_prose(180)
        )
        student = "\n\n".join(
            [
                "Dear principal, I think we should let students use phones at lunch before returning to class.",
                "In every class, teachers ask students to focus on the function of group projects and return work on time.",
                "When we let students import ideas from their own lives, they care much more about class discussions.",
                _make_english_prose(140),
            ]
        )
        self.assertTrue(cal.check_text_support(academic).supported)
        self.assertTrue(cal.check_text_support(student).supported)

    def test_rejects_non_english_code_math_tables_and_references(self) -> None:
        russian = "Это научная статья о влиянии климата на урожайность пшеницы в северных регионах. " * 20
        spanish = (
            "Los investigadores analizaron los datos climáticos de varias regiones rurales durante "
            "el otoño y concluyeron que la humedad del suelo antes de la tormenta influye mucho "
            "más en el caudal de los ríos que la lluvia acumulada durante toda la semana. "
        ) * 10
        code = "\n".join(
            [
                "import math",
                "from dataclasses import dataclass",
                "def compute_score(values: list[float]) -> float:",
                "    total = 0.0;",
                "    for idx, val in enumerate(values):",
                "        if val != 0.0 && idx >= 0:",
                "            total += math.sqrt(val);",
                "    return total;",
                "class DetectorPipeline {",
                "    const alpha = 0.005;",
                "    return items.map((x) => x * 2);",
                "}",
            ]
            * 4
        )
        math_doc = (
            r"Let $\mathcal{L}(\theta) = \sum_{i=1}^{n} \frac{1}{n} \log p_\theta(x_i \mid x_{<i})$. "
            r"Then $\nabla_\theta \mathcal{L} = \int_0^\infty \alpha_k \beta_k \exp(-\gamma_k x)\,dx \leq \epsilon$. "
            r"\begin{equation} \sum_{j=1}^m \frac{\partial f}{\partial x_j} = 0 \end{equation} "
        ) * 10
        table_doc = "\n".join(
            [
                "| Model | Clean AUROC | TPR@1% | OOD FPR | CP95 |",
                "|---|---:|---:|---:|---:|",
                "| Qwen-0.5B | 0.8530 | 0.5625 | 0.0133 | 0.0239 |",
                "| Qwen-1.5B | 0.8464 | 0.5162 | 0.0133 | 0.0239 |",
                "| FastDetect | 0.8501 | 0.4815 | 0.0033 | 0.0105 |",
                "| RoBERTa | 0.9100 | 0.7200 | 0.0050 | 0.0129 |",
            ]
            * 4
        )
        refs_doc = "\n".join(
            [
                "[1] Hans, A., Schwarzschild, A., Cherepanova, V., et al. (2024). Spotting LLMs With Binoculars. ICML 2024, pp. 123-145. doi:10.48550/arXiv.2401.12070.",
                "[2] Bao, G., Zhao, Y., Teng, Z., et al. (2024). Fast-DetectGPT: Efficient Zero-Shot Detection. ICLR 2024, pp. 1-19. doi:10.48550/arXiv.2310.05130.",
                "[3] Dugan, L., Hwang, A., Trhlik, F., et al. (2024). RAID: A Shared Benchmark. ACL 2024, vol. 1, pp. 400-425. https://arxiv.org/abs/2405.07940.",
                "[4] Guo, C., Pleiss, G., Sun, Y., et al. (2017). On Calibration of Modern Neural Networks. ICML 2017, pp. 1321-1330. doi:10.5555/3305381.3305518.",
                "[5] Zhu, B., et al. (2025). Conformal Calibration for AI Text Detection. ACL 2025, pp. 50-65. https://arxiv.org/abs/2505.05084.",
            ]
            * 3
        )

        self.assertEqual(cal.check_text_support("").reason, "empty")
        self.assertFalse(cal.check_text_support(russian).supported)
        self.assertFalse(cal.check_text_support(spanish).supported)
        self.assertFalse(cal.check_text_support(code).supported)
        self.assertFalse(cal.check_text_support(math_doc).supported)
        self.assertFalse(cal.check_text_support(table_doc).supported)
        self.assertFalse(cal.check_text_support(refs_doc).supported)

    def test_ai_cliche_words_never_influence_support_or_verdict(self) -> None:
        plain = _make_english_prose(320, include_cliches=False)
        cliche = _make_english_prose(320, include_cliches=True)
        r_plain = cal.decide_verdict(plain, p_z=0.40, p_t=0.35)
        r_cliche = cal.decide_verdict(cliche, p_z=0.40, p_t=0.35)
        self.assertEqual(r_plain.verdict, cal.VERDICT_NO_STRONG_SIGNAL)
        self.assertEqual(r_cliche.verdict, cal.VERDICT_NO_STRONG_SIGNAL)
        self.assertTrue(cal.check_text_support(cliche).supported)


class TestPartialMahalanobisOOD(unittest.TestCase):
    def test_projects_out_top_domain_components_and_catches_residual_anomalies(self) -> None:
        rng = np.random.default_rng(42)
        n, d = 300, 32
        # Top 3 axes have huge domain/topic variance (std=20); axes 3..31 have small variance (std=1).
        scales = np.array([20.0, 18.0, 15.0] + [1.0] * (d - 3))
        x_cal = rng.normal(0.0, 1.0, size=(n, d)) * scales
        groups = [f"g{i // 10}" for i in range(n)]

        gate = cal.PartialMahalanobisOOD.fit(
            {"general": x_cal},
            groups_by_stratum={"general": groups},
            drop_top_k=3,
            n_components=16,
            quantile=0.99,
            n_folds=5,
            seed=13,
        )

        # Fresh in-distribution sample with large shift strictly along PC 0 (top domain axis) stays ID.
        topic_shifted = np.zeros(d)
        topic_shifted[0] = 60.0
        flagged_topic, dist_topic, thr = gate.is_ood(topic_shifted, "general")
        self.assertFalse(flagged_topic, msg=f"topic shift along dropped PC0 tripped OOD: {dist_topic} > {thr}")

        # Residual-axis anomaly (orthogonal to top 3 PCs) must be flagged OOD.
        residual_ood = np.zeros(d)
        residual_ood[6] = 12.0
        flagged_ood, dist_ood, _ = gate.is_ood(residual_ood, "general")
        self.assertTrue(flagged_ood, msg=f"residual anomaly missed: {dist_ood} <= {thr}")

        # Out-of-fold threshold calibration prevents leverage collapse on fresh i.i.d. test samples.
        x_fresh = rng.normal(0.0, 1.0, size=(400, d)) * scales
        fresh_flags = [gate.is_ood(row, "general")[0] for row in x_fresh]
        self.assertLessEqual(float(np.mean(fresh_flags)), 0.05)

        # Serialization roundtrip matches exact distance and decision.
        restored = cal.PartialMahalanobisOOD.from_dict(gate.to_dict())
        self.assertAlmostEqual(restored.distance(residual_ood, "general"), dist_ood, places=9)
        self.assertEqual(restored.is_ood(residual_ood, "general")[0], flagged_ood)

    def test_rejects_bad_dimensions_and_non_finite_embeddings(self) -> None:
        rng = np.random.default_rng(1)
        gate = cal.PartialMahalanobisOOD.fit(
            {"general": rng.normal(size=(60, 12))},
            drop_top_k=2,
            n_components=6,
            n_folds=3,
        )
        with self.assertRaises(ValueError):
            gate.distance(np.zeros(8), "general")
        with self.assertRaises(ValueError):
            gate.distance(np.zeros(12), "missing")
        with self.assertRaises(ValueError):
            bad = np.zeros(12)
            bad[0] = math.nan
            gate.distance(bad, "general")


class TestFourOutputDecisionRules(unittest.TestCase):
    def test_default_config_matches_frozen_ad16_spec(self) -> None:
        cfg = cal.DecisionConfig()
        self.assertEqual(cfg.min_words, 150)
        self.assertEqual(cfg.long_text_words, 300)
        self.assertEqual(cfg.alpha_short, 0.002)
        self.assertEqual(cfg.alpha_ai, 0.005)
        self.assertEqual(cfg.alpha_edit, 0.005)
        self.assertEqual(cfg.alpha_edit_support, 0.05)
        self.assertEqual(cfg.alpha_no_signal, 0.20)

    def test_pre_scoring_gates_precedence_and_short_text_alpha_002(self) -> None:
        short_149 = _make_english_prose(149)
        r_short = cal.decide_verdict(short_149, p_z=0.0001, p_t=0.0001)
        self.assertEqual(r_short.verdict, cal.VERDICT_INSUFFICIENT_TEXT)
        self.assertFalse(r_short.scores_displayed)
        self.assertEqual(r_short.length_bin, "under_150")

        mid_200 = _make_english_prose(200)
        # OOD gate fires before verdict scoring.
        r_ood = cal.decide_verdict(
            mid_200, p_z=0.0001, p_t=0.0001, ood_flagged=True, ood_distance=15.0, ood_threshold=8.0
        )
        self.assertEqual(r_ood.verdict, cal.VERDICT_INCONCLUSIVE_OOD)
        self.assertFalse(r_ood.scores_displayed)

        # 150-299 words requires strict alpha_short = 0.002 on BOTH families (reachable at k=0 on n>=749).
        r_mid_ai = cal.decide_verdict(mid_200, p_z=0.002, p_t=0.002)
        self.assertEqual(r_mid_ai.verdict, cal.VERDICT_AI_GENERATED)
        self.assertTrue(r_mid_ai.scores_displayed)

        r_mid_fail_short = cal.decide_verdict(mid_200, p_z=0.0021, p_t=0.0021)
        self.assertEqual(r_mid_fail_short.verdict, cal.VERDICT_INCONCLUSIVE)

        # 150-299 words does not emit AI-edited even when p_e is low.
        r_mid_no_edit = cal.decide_verdict(mid_200, p_z=0.02, p_t=0.40, p_e=0.001)
        self.assertEqual(r_mid_no_edit.verdict, cal.VERDICT_INCONCLUSIVE)

        r_mid_clean = cal.decide_verdict(mid_200, p_z=0.35, p_t=0.25)
        self.assertEqual(r_mid_clean.verdict, cal.VERDICT_NO_STRONG_SIGNAL)

    def test_long_text_four_output_rules_and_boundaries(self) -> None:
        long_320 = _make_english_prose(320)

        # Exact boundary <= 0.005 on both -> AI-generated (beats AI-edited).
        r_ai = cal.decide_verdict(long_320, p_z=0.005, p_t=0.005, p_e=0.001)
        self.assertEqual(r_ai.verdict, cal.VERDICT_AI_GENERATED)

        # Cross-family disagreement -> Inconclusive.
        self.assertEqual(cal.decide_verdict(long_320, p_z=0.001, p_t=0.50).verdict, cal.VERDICT_INCONCLUSIVE)
        self.assertEqual(cal.decide_verdict(long_320, p_z=0.50, p_t=0.001).verdict, cal.VERDICT_INCONCLUSIVE)

        # AI-edited / paraphrased requires p_e <= 0.005 AND at least one of p_z, p_t <= 0.05.
        r_edit = cal.decide_verdict(long_320, p_z=0.04, p_t=0.30, p_e=0.005)
        self.assertEqual(r_edit.verdict, cal.VERDICT_AI_EDITED)
        # Without support (both p_z, p_t > 0.05), p_e alone stays Inconclusive.
        r_edit_unsupported = cal.decide_verdict(long_320, p_z=0.08, p_t=0.10, p_e=0.001)
        self.assertEqual(r_edit_unsupported.verdict, cal.VERDICT_INCONCLUSIVE)
        # When p_e is None (v1), AI-edited is never emitted.
        r_v1 = cal.decide_verdict(long_320, p_z=0.02, p_t=0.02, p_e=None)
        self.assertEqual(r_v1.verdict, cal.VERDICT_INCONCLUSIVE)

        # No strong AI signal requires strict > 0.2 on both families (never "Human").
        r_boundary = cal.decide_verdict(long_320, p_z=0.2, p_t=0.2)
        self.assertEqual(r_boundary.verdict, cal.VERDICT_INCONCLUSIVE)
        r_clean = cal.decide_verdict(long_320, p_z=0.2001, p_t=0.2001)
        self.assertEqual(r_clean.verdict, cal.VERDICT_NO_STRONG_SIGNAL)
        self.assertNotIn("Human", r_clean.verdict)

    def test_hygiene_integrity_notice_is_decoupled_from_verdict(self) -> None:
        base = _make_english_prose(320)
        # Heavy Cyrillic homoglyph + zero-width obfuscation must still pass Step 1 after Step 0 hygiene.
        obfuscated = (
            base.replace("e", "\u0435")
            .replace("o", "\u043e")
            .replace("a", "\u0430")
            .replace("the ", "t\u200bh\u0435 ", 12)
        )
        r = cal.decide_verdict(obfuscated, p_z=0.60, p_t=0.70)
        self.assertTrue(r.integrity_notice)
        self.assertEqual(r.integrity_message, "Hidden or substituted characters found")
        self.assertEqual(r.verdict, cal.VERDICT_NO_STRONG_SIGNAL)


class TestEvalCalibrationHarness(unittest.TestCase):
    def test_normalize_for_roberta_collapses_paragraph_breaks_and_hygiene_artifacts(self) -> None:
        raw = "First paragraph.\n\nSecond\u200b paragraph.\n\nThird line."
        norm = ec.normalize_for_roberta(raw)
        self.assertNotIn("\n", norm)
        self.assertNotIn("\u200b", norm)
        self.assertEqual(norm, "First paragraph. Second paragraph. Third line.")

    def test_ellipse_proficiency_band_bucketing(self) -> None:
        self.assertEqual(ec.ellipse_proficiency_band(1.5), "low_1.5_2.5")
        self.assertEqual(ec.ellipse_proficiency_band(2.5), "low_1.5_2.5")
        self.assertEqual(ec.ellipse_proficiency_band(3.0), "mid_3.0")
        self.assertEqual(ec.ellipse_proficiency_band(3.5), "high_3.5_5.0")
        self.assertEqual(ec.ellipse_proficiency_band(5.0), "high_3.5_5.0")

    def test_domain_mapping_and_leak_detection_in_load_v1_datasets(self) -> None:
        self.assertEqual(ec.map_raid_domain_to_stratum("abstracts"), "academic_stem")
        for dom in ("books", "news", "reddit", "reviews", "wiki"):
            self.assertEqual(ec.map_raid_domain_to_stratum(dom), "general")
        with self.assertRaises(ValueError):
            ec.map_raid_domain_to_stratum("poetry")

        with tempfile.TemporaryDirectory() as tmp:
            cal_p = Path(tmp) / "cal.jsonl"
            raid_p = Path(tmp) / "raid.jsonl"
            cal_p.write_text(
                json.dumps({"id": "c1", "stratum": "general", "split": "cal", "clean_text": "hello"}) + "\n",
                encoding="utf-8",
            )
            # Inject source_id leak between train and test.
            raid_rows = [
                {"id": "r1", "source_id": "s_leak", "domain": "news", "split": "train", "y": 0, "attack": "none", "clean_text": "a"},
                {"id": "r2", "source_id": "s_leak", "domain": "news", "split": "test", "y": 1, "attack": "none", "clean_text": "b"},
            ]
            raid_p.write_text("\n".join(json.dumps(r) for r in raid_rows) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ec.load_v1_datasets(cal_p, raid_p)

    def test_run_ablations_end_to_end_synthetic_matches_frozen_spec(self) -> None:
        rng = np.random.default_rng(13)
        cal_rows = []
        for st in cal.STRATA:
            for sp, n_sp in (("cal", 30), ("locked_ood_test", 18)):
                for i in range(n_sp):
                    wc = 120 if i % 6 == 0 else (220 if i % 2 == 0 else 340)
                    row = {
                        "id": f"{st}:{sp}:{i}",
                        "stratum": st,
                        "domain": (
                            "pubmed_biomed"
                            if st == "academic_stem"
                            else ("ellipse_ell" if st == "student_l2" else "news")
                        ),
                        "group_id": f"{st}_g_{i % 6}",
                        "split": sp,
                        "clean_text": _make_english_prose(wc),
                        "word_count": wc,
                        "length_bin": cal.length_bin_for_words(wc),
                        "hygiene_notice": False,
                        "hygiene_anomaly_count": 0,
                    }
                    if st == "student_l2":
                        row["proficiency_overall"] = [2.5, 3.0, 4.0][i % 3]
                    cal_rows.append(row)

        raid_rows = []
        for sp, n_sp, atk in (
            ("train", 16, "none"),
            ("val_cal", 24, "none"),
            ("test", 24, "none"),
            ("test", 12, "whitespace"),
        ):
            for i in range(n_sp):
                y = i % 2
                wc = 120 if i % 6 == 0 else (210 if i % 2 == 0 else 330)
                dom = "abstracts" if i % 3 == 0 else "news"
                raid_rows.append(
                    {
                        "id": f"raid:{sp}:{atk}:{i}",
                        "source_id": f"src:{sp}:{atk}:{i}",
                        "domain": dom,
                        "stratum": ec.map_raid_domain_to_stratum(dom),
                        "split": sp,
                        "attack": atk,
                        "y": y,
                        "clean_text": _make_english_prose(wc),
                        "word_count": wc,
                        "length_bin": cal.length_bin_for_words(wc),
                        "hygiene_notice": False,
                        "hygiene_anomaly_count": 0,
                    }
                )

        # Paraphrase test mirrors the real confound: human only in abstracts+reviews, AI across 4 domains.
        para_specs = [
            ("abstracts", 0, 8),
            ("abstracts", 1, 6),
            ("reviews", 0, 8),
            ("reviews", 1, 6),
            ("news", 1, 6),
            ("wiki", 1, 6),
        ]
        p_idx = 0
        for dom, y, cnt in para_specs:
            for j in range(cnt):
                wc = 220 if j % 2 == 0 else 340
                raid_rows.append(
                    {
                        "id": f"raid:para:{p_idx}",
                        "source_id": f"src:para:{p_idx}",
                        "domain": dom,
                        "stratum": ec.map_raid_domain_to_stratum(dom),
                        "split": "paraphrase_test",
                        "attack": "paraphrase",
                        "y": y,
                        "clean_text": _make_english_prose(wc),
                        "word_count": wc,
                        "length_bin": cal.length_bin_for_words(wc),
                        "hygiene_notice": False,
                        "hygiene_anomaly_count": 0,
                    }
                )
                p_idx += 1

        cal_df = pd.DataFrame(cal_rows)
        raid_df = pd.DataFrame(raid_rows)
        all_ids = cal_df["id"].tolist() + raid_df["id"].tolist()
        y_all = np.array([0] * len(cal_df) + raid_df["y"].tolist(), dtype=np.int64)

        zs_data: dict[str, object] = {"id": all_ids}
        for col in zs.SCORE_COLS:
            zs_data[col] = rng.normal(0.0, 1.0, size=len(all_ids)) + 3.0 * y_all
        zs_df = pd.DataFrame(zs_data)
        rob_df = pd.DataFrame(
            {"id": all_ids, "logit_margin": rng.normal(-1.0, 1.0, size=len(all_ids)) + 4.0 * y_all}
        )
        embeddings = rng.normal(0.0, 1.0, size=(len(all_ids), 24)).astype(np.float32)
        ft_embeddings = embeddings.copy()
        # Simulate a fine-tuned classifier pushing AI representations off the human manifold.
        ft_embeddings[y_all == 1, 10:] += 8.0

        report = ec.run_ablations(
            cal_df,
            raid_df,
            zs_df,
            rob_df,
            embeddings,
            scale="0.5b",
            finetuned_embeddings=ft_embeddings,
            n_boot=200,
        )
        rendered = json.dumps(report, allow_nan=False)
        self.assertGreater(len(rendered), 500)
        self.assertFalse(report["ai_cliche_in_decision_rules"])
        self.assertFalse(report["p_e_enabled_in_v1"])
        self.assertEqual(report["decision_config"]["alpha_short"], 0.002)

        # Calibration strictly excludes < 150-word rows (30 total -> 25 >= 150w per stratum).
        self.assertEqual(report["splits"]["calibration_pool_cal_all_n"], 90)
        self.assertEqual(report["splits"]["calibration_pool_cal_150plus_n"], 75)
        self.assertEqual(
            report["splits"]["calibration_pool_cal_150plus_by_stratum"],
            {"academic_stem": 25, "general": 25, "student_l2": 25},
        )

        # Decision 3A: paraphrase raw AUROC must be domain-matched (abstracts + reviews), never unadjusted pooled.
        para_raw = report["raw_family_aurocs"]["paraphrase_test"]
        self.assertIn("domain_matched_abstracts_reviews", para_raw)
        self.assertIn("per_domain", para_raw)
        self.assertNotIn("zero_shot", para_raw)
        self.assertNotIn("unadjusted_pooled", para_raw)

        # Decision 2A: Ablation 1 compares global_raw vs stratum_raw (2B) vs stratum_covariate (2A).
        for mode in ("global_raw", "stratum_raw", "stratum_covariate"):
            self.assertIn(mode, report["ablation_1_conformal_granularity"])
            entry = report["ablation_1_conformal_granularity"][mode]
            self.assertIn("locked_ood_test_150plus_by_stratum", entry)
            self.assertIn("locked_ood_test_all_by_stratum", entry)
            self.assertIn("domain_matched_abstracts_reviews", entry["raid_paraphrase_test"])
            self.assertIn("per_domain", entry["raid_paraphrase_test"])

        self.assertIn("cross_family_binoculars_and_roberta", report["ablation_2_combination_and_families"])
        self.assertIn("cross_family_lastde_inst_and_roberta", report["ablation_2_combination_and_families"])
        self.assertIn("score_avg_prob_a005", report["ablation_2_combination_and_families"])
        self.assertIn("with_length_gate", report["ablation_3_length_bins"])
        self.assertIn("without_length_gate", report["ablation_3_length_bins"])
        self.assertIn("mahalanobis_comparison", report["ablation_4_ood_gate"])
        self.assertIn("with_ood_gate_pretrained_partial_drop5", report["ablation_4_ood_gate"])
        self.assertIn("with_ood_gate_finetuned_partial_drop5", report["ablation_4_ood_gate"])
        ft_comp = report["ablation_4_ood_gate"]["mahalanobis_comparison"]["finetuned_partial_drop5"]
        self.assertGreater(
            ft_comp["raid_test_clean_150plus_ood_flag_rate_by_class"]["ai_150plus"]["rate"],
            0.5,
        )
        self.assertIn(
            "locked_ood_test_150plus_ellipse_by_proficiency_band",
            report["ablation_5_subdomain_diagnostic"],
        )
        self.assertIn("roberta_calibration_tail_diagnostic", report["length_covariate_models"])
        self.assertIn("ai_150plus_by_domain", ft_comp["raid_test_clean_150plus_ood_flag_rate_by_class"])

    def test_evaluate_single_family_and_word_count_mismatch_safety(self) -> None:
        calib = cal.MondrianConformalCalibrator.from_records(
            scores=np.linspace(-2.0, 2.0, 300),
            strata=["general"] * 300,
            word_counts=[250] * 300,
        )
        # Deliberately pass stale row.word_count=100 while clean_text has 320 words (must not crash).
        df = pd.DataFrame(
            [
                {
                    "id": "d1",
                    "stratum": "general",
                    "clean_text": _make_english_prose(320),
                    "word_count": 100,
                    "length_bin": "300_plus",
                },
                {
                    "id": "d2",
                    "stratum": "general",
                    "clean_text": _make_english_prose(90),
                    "word_count": 90,
                    "length_bin": "under_150",
                },
            ]
        )
        scores = np.array([10.0, 10.0])
        _, v_gated = ec.evaluate_single_family_conformal(df, scores, calib, alpha=0.005, mode="stratum_raw", length_gate=True)
        self.assertEqual(v_gated, [cal.VERDICT_AI_GENERATED, cal.VERDICT_INSUFFICIENT_TEXT])

        _, v_nogate = ec.evaluate_cross_family_pipeline(
            df, scores, scores, calib, calib, mode="stratum_raw", apply_length_gate=False
        )
        self.assertEqual(v_nogate, [cal.VERDICT_AI_GENERATED, cal.VERDICT_AI_GENERATED])


if __name__ == "__main__":
    unittest.main()
