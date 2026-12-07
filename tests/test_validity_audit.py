"""Unit tests for pre-AD-16 statistical validity audit (Tasks 3-5): bootstrap CIs & formatting probe."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import eval_validity_audit as eva
import hygiene


class TestPairedGroupBootstrap(unittest.TestCase):
    def test_fast_auroc_matches_sklearn_with_ties_and_rejects_bad_inputs(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
        scores = np.array([0.1, 0.4, 0.4, 0.4, 0.7, 0.9, 0.2, 0.7])
        self.assertAlmostEqual(eva.fast_auroc(y, scores), float(roc_auc_score(y, scores)), places=12)

        with self.assertRaises(ValueError):
            eva.fast_auroc(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            eva.fast_auroc(np.array([0, 1]), np.array([0.1, float("nan")]))

    def test_paired_group_bootstrap_ci_resamples_by_group_and_is_reproducible(self) -> None:
        rng = np.random.default_rng(13)
        groups = np.repeat(np.arange(80), 2)
        y = np.tile(np.array([0, 1]), 80)
        scores_a = y * 1.2 + rng.normal(0.0, 0.8, size=len(y))
        scores_b = y * 2.4 + rng.normal(0.0, 0.8, size=len(y))

        ci_a1 = eva.paired_group_bootstrap_ci(y, scores_a, groups, eva.fast_auroc, n_boot=400, seed=13)
        ci_a2 = eva.paired_group_bootstrap_ci(y, scores_a, groups, eva.fast_auroc, n_boot=400, seed=13)
        self.assertEqual(ci_a1, ci_a2)
        self.assertEqual(ci_a1["n_groups"], 80)
        self.assertEqual(ci_a1["n_boot"], 400)
        self.assertLessEqual(ci_a1["ci_low"], ci_a1["estimate"])
        self.assertLessEqual(ci_a1["estimate"], ci_a1["ci_high"])

        diff_ab = eva.paired_group_bootstrap_diff_ci(
            y, scores_a, scores_b, groups, eva.fast_auroc, n_boot=400, seed=13
        )
        self.assertGreater(diff_ab["diff"], 0.0)
        self.assertGreater(diff_ab["ci_low"], 0.0)
        self.assertTrue(diff_ab["excludes_zero"])

        # Identical scores must yield exact zero difference and excludes_zero=False.
        diff_same = eva.paired_group_bootstrap_diff_ci(
            y, scores_a, scores_a, groups, eva.fast_auroc, n_boot=200, seed=13
        )
        self.assertEqual(diff_same["diff"], 0.0)
        self.assertFalse(diff_same["excludes_zero"])

    def test_rate_at_threshold_bootstrap_handles_binary_indicator(self) -> None:
        groups = np.array([f"g{i}" for i in range(100)])
        scores = np.linspace(0.0, 1.0, 100)
        y = np.ones(100, dtype=int)
        ci = eva.paired_group_bootstrap_ci(
            y,
            scores,
            groups,
            lambda _yb, sb: float((sb >= 0.5).mean()),
            n_boot=400,
            seed=13,
            require_both_classes=False,
        )
        self.assertAlmostEqual(ci["estimate"], 0.5, places=4)
        self.assertLess(ci["ci_low"], 0.5)
        self.assertGreater(ci["ci_high"], 0.5)

        # Verify threshold-rate helpers and single-group error guard.
        y_mix = np.array([0] * 40 + [1] * 40)
        g_mix = np.array([f"src_{i}" for i in range(80)])
        sa = np.r_[np.zeros(40), np.linspace(0.0, 1.0, 40)]
        sb = np.r_[np.zeros(40), np.linspace(0.4, 1.4, 40)]
        rc = eva._rate_ci_on_class(y_mix, sa, g_mix, thr=0.5, target_class=1, n_boot=200, seed=13)
        self.assertAlmostEqual(rc["estimate"], 0.5, places=4)
        diff = eva._paired_diff_rate_at_thrs(
            y_mix, sa, 0.5, sb, 0.5, g_mix, target_class=1, n_boot=200, seed=13
        )
        self.assertGreater(diff["diff"], 0.3)
        self.assertTrue(diff["excludes_zero"])
        with self.assertRaises(ValueError):
            eva.paired_group_bootstrap_ci(
                np.array([0, 1]), np.array([0.1, 0.9]), np.array(["same", "same"]), eva.fast_auroc, n_boot=100
            )


class TestFormattingShortcutProbe(unittest.TestCase):
    def test_extract_formatting_features_counts_all_artifact_families(self) -> None:
        raw = "Hello , world  \nSecond line  here.\n\n“Curly” and \"straight\" café!\n"
        feats = eva.extract_formatting_features(raw)
        self.assertEqual(tuple(feats.keys()), eva.FORMATTING_FEATURES)
        self.assertEqual(feats["newline_count"], 4.0)
        self.assertEqual(feats["double_newline_count"], 1.0)
        self.assertEqual(feats["double_space_count"], 2.0)  # trailing '  ' + '  here'
        self.assertEqual(feats["trailing_whitespace_lines"], 1.0)
        self.assertEqual(feats["space_before_punct_count"], 1.0)
        self.assertAlmostEqual(feats["curly_quote_share"], 0.5, places=6)
        self.assertGreater(feats["non_ascii_ratio"], 0.0)

        cleaned = hygiene.clean_hygiene(raw).cleaned_text
        c_feats = eva.extract_formatting_features(cleaned)
        self.assertEqual(c_feats["double_space_count"], 0.0)
        self.assertEqual(c_feats["trailing_whitespace_lines"], 0.0)
        self.assertEqual(c_feats["double_newline_count"], 1.0)
        self.assertLess(c_feats["newline_count"], feats["newline_count"])

    def test_run_formatting_probe_detects_raw_shortcut_and_measures_hygiene_drop(self) -> None:
        # Synthetic corpus where raw human rows have hard 40-char single newlines and AI rows do not.
        rows = []
        for split, n_each in (("train", 40), ("test", 30)):
            for i in range(n_each):
                base = f"Sentence one about topic {i}. Sentence two adds detail. Sentence three ends."
                human_raw = base.replace(". ", ".\n") + "  \n"
                ai_raw = base + " Additional prose."
                for y_val, raw in ((0, human_raw), (1, ai_raw)):
                    rows.append(
                        {
                            "id": f"{split}:{i}:{y_val}",
                            "source_id": f"{split}_src_{i}_{y_val}",
                            "domain": "abstracts" if i % 2 == 0 else "news",
                            "split": split,
                            "attack": "none",
                            "y": y_val,
                            "raw_text": raw,
                            "clean_text": hygiene.clean_hygiene(raw).cleaned_text.strip(),
                            "collapsed_text": hygiene.clean_hygiene(raw, collapse_newlines=True).cleaned_text.strip(),
                        }
                    )
        df = pd.DataFrame(rows)
        res = eva.run_formatting_probe(
            df[df.split == "train"].reset_index(drop=True),
            df[df.split == "test"].reset_index(drop=True),
            n_boot=200,
            seed=13,
        )
        self.assertGreater(res["raw"]["overall"]["estimate"], 0.95)
        self.assertLess(res["hygiene"]["overall"]["estimate"], 0.65)
        self.assertLess(res["hygiene_collapse_newlines"]["overall"]["estimate"], 0.65)
        self.assertLess(res["hygiene_minus_raw"]["overall"]["ci_high"], 0.0)
        self.assertTrue(res["hygiene_minus_raw"]["overall"]["excludes_zero"])
        self.assertTrue(res["hygiene_collapse_newlines_minus_raw"]["overall"]["excludes_zero"])
        self.assertIn("abstracts", res["raw"]["by_domain"])
        self.assertIn("news", res["raw"]["by_domain"])
        self.assertEqual(len(res["raw"]["top_feature_weights"]), len(eva.FORMATTING_FEATURES))


if __name__ == "__main__":
    unittest.main()
