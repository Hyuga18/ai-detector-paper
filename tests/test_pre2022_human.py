"""Focused tests for pre-2022 human academic text filtering, thresholds, caching, and summaries."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import eval_pre2022_human as mod


def _synthetic_frames():
    df = pd.DataFrame(
        [
            {"id": "d1", "source": "s", "domain": "arxiv_cs", "primary_category": "cs.LG", "title": "t1", "text": "Alpha beta gamma."},
            {"id": "d2", "source": "s", "domain": "arxiv_cs", "primary_category": "cs.CL", "title": "t2", "text": "Delta epsilon zeta."},
            {"id": "d3", "source": "s", "domain": "pubmed_biomed", "primary_category": "biomed", "title": "t3", "text": "Eta theta iota."},
            {"id": "d4", "source": "s", "domain": "pubmed_biomed", "primary_category": "biomed", "title": "t4", "text": "Kappa lambda mu."},
        ]
    )
    scored = pd.DataFrame(
        [
            {"id": "d1", "domain": "arxiv_cs", "primary_category": "cs.LG", "word_count": 100, "sent_count": 5, "mean_sent_len": 20.0, "sent_len_cv": 0.2, "mattr_50": 0.8, "ai_cliche_count": 1, "mean_nll": 3.1, "ppl_lr": 0.9, "binoculars": -0.8, "distilroberta": 5.0, "distilroberta_wrapped78": -5.0},
            {"id": "d2", "domain": "arxiv_cs", "primary_category": "cs.CL", "word_count": 120, "sent_count": 6, "mean_sent_len": 20.0, "sent_len_cv": 0.3, "mattr_50": 0.7, "ai_cliche_count": 0, "mean_nll": 3.4, "ppl_lr": 0.2, "binoculars": -1.1, "distilroberta": 6.0, "distilroberta_wrapped78": -6.0},
            {"id": "d3", "domain": "pubmed_biomed", "primary_category": "biomed", "word_count": 150, "sent_count": 7, "mean_sent_len": 21.4, "sent_len_cv": 0.4, "mattr_50": 0.75, "ai_cliche_count": 0, "mean_nll": 2.5, "ppl_lr": 0.8, "binoculars": -0.85, "distilroberta": -2.0, "distilroberta_wrapped78": -4.0},
            {"id": "d4", "domain": "pubmed_biomed", "primary_category": "biomed", "word_count": 180, "sent_count": 8, "mean_sent_len": 22.5, "sent_len_cv": 0.5, "mattr_50": 0.72, "ai_cliche_count": 0, "mean_nll": 3.8, "ppl_lr": 0.1, "binoculars": -1.2, "distilroberta": 4.5, "distilroberta_wrapped78": -5.5},
        ]
    )
    thresholds = {
        "ppl_lr": {"thr_1pct_fpr": 0.7, "thr_5pct_fpr": 0.5},
        "binoculars": {"thr_1pct_fpr": -0.88, "thr_5pct_fpr": -0.95},
        "distilroberta": {"thr_1pct_fpr": 4.0, "thr_5pct_fpr": 0.0},
    }
    return df, scored, thresholds


class TestPre2022HumanHelpers(unittest.TestCase):
    def test_clean_text_unwraps_hard_linebreaks_and_handles_none(self):
        raw = "  A fully differential\ncalculation in quantum\n  chromodynamics.  "
        self.assertEqual(
            mod.clean_text(raw),
            "A fully differential calculation in quantum chromodynamics.",
        )
        self.assertEqual(mod.clean_text(None), "")

    def test_is_clean_prose_filters_latex_pretokenized_anon_and_short(self):
        good = " ".join(["This paper studies seasonal rainfall patterns across coastal stations."] * 10)
        self.assertTrue(mod.is_clean_prose(good, min_words=80))
        self.assertFalse(mod.is_clean_prose("Too short abstract.", min_words=80))
        self.assertFalse(mod.is_clean_prose(good + " For $x > 0$ we prove convergence.", min_words=80))
        self.assertFalse(mod.is_clean_prose(good + r" Using \alpha regularization.", min_words=80))
        self.assertFalse(mod.is_clean_prose(good.replace(".", " ."), min_words=80))
        self.assertFalse(mod.is_clean_prose(good + " First , second , third.", min_words=80))
        self.assertFalse(mod.is_clean_prose(good + " My friend @PERSON2 agreed.", min_words=80))

    def test_is_pre2022_arxiv_id_boundaries(self):
        self.assertTrue(mod.is_pre2022_arxiv_id("0704.0001"))
        self.assertTrue(mod.is_pre2022_arxiv_id("1901.01234"))
        self.assertTrue(mod.is_pre2022_arxiv_id("2112.99999v2"))
        self.assertTrue(mod.is_pre2022_arxiv_id("2210.00001"))
        self.assertFalse(mod.is_pre2022_arxiv_id("2211.00001"))
        self.assertFalse(mod.is_pre2022_arxiv_id("2305.12345"))
        self.assertFalse(mod.is_pre2022_arxiv_id("0612.01234"))
        self.assertFalse(mod.is_pre2022_arxiv_id("2000.01234"))
        self.assertFalse(mod.is_pre2022_arxiv_id("2013.01234"))
        self.assertFalse(mod.is_pre2022_arxiv_id("2004.03765xyz"))
        self.assertFalse(mod.is_pre2022_arxiv_id("not-an-id"))

    def test_mattr_bounds_edge_cases_and_validation(self):
        unique_words = [f"word{i}" for i in range(60)]
        self.assertAlmostEqual(mod.mattr(unique_words, window=50), 1.0, places=6)
        self.assertAlmostEqual(mod.mattr(["a", "b", "a", "c"], window=50), 0.75, places=6)

        # Explicitly exercises out_w == in_w sliding step.
        constant = ["same"] * 60
        self.assertAlmostEqual(mod.mattr(constant, window=50), 1 / 50, places=6)

        repetitive = ["the", "model", "works", "well"] * 20
        score = mod.mattr(repetitive, window=50)
        self.assertGreater(score, 0.0)
        self.assertLess(score, 0.15)
        self.assertEqual(mod.mattr([], window=50), 0.0)
        with self.assertRaises(ValueError):
            mod.mattr(["word"], window=0)

    def test_linguistic_features_captures_dispersion_and_cliches(self):
        text = (
            "Short point. "
            "This study delves into a crucial and intricate mechanism governing cellular transport across membranes in detail. "
            "Results held."
        )
        feats = mod.linguistic_features(text)
        self.assertEqual(feats["sent_count"], 3)
        self.assertGreater(feats["sent_len_cv"], 0.5)
        self.assertEqual(feats["ai_cliche_count"], 3)
        self.assertGreater(feats["mattr_50"], 0.8)

    def test_text_prefix_normalizes_whitespace_for_leak_guard(self):
        a = "In recent years,\ndeep learning   has rapidly grown."
        b = "in recent years, deep learning has rapidly grown."
        self.assertEqual(mod.text_prefix(a), mod.text_prefix(b))

    def test_threshold_at_fpr_exact_does_not_collapse_on_flat_roc(self):
        # 100 humans scored 0..99, 100 AI scored 99.5..198.5 -> TPR is already 1.0 at FPR=0.01.
        y = np.array([0] * 100 + [1] * 100)
        scores = np.r_[np.arange(100, dtype=float), np.arange(100, dtype=float) + 99.5]
        thr5, tpr5, fpr5 = mod.threshold_at_fpr_exact(y, scores, max_fpr=0.05)
        self.assertAlmostEqual(fpr5, 0.05, places=6)
        self.assertAlmostEqual(tpr5, 1.0, places=6)
        self.assertLess(thr5, 99.0)

    def test_raid_newline_stats_handles_normal_and_empty_slices(self):
        df = pd.DataFrame(
            [
                {"domain": "abstracts", "model": "human", "generation": "line1\nline2\nline3"},
                {"domain": "abstracts", "model": "human", "generation": "a\nb"},
                {"domain": "abstracts", "model": "gpt4", "generation": "single line"},
                {"domain": "abstracts", "model": "chatgpt", "generation": "one\ntwo"},
                {"domain": "solo", "model": "human", "generation": "no ai here"},
            ]
        )
        stats = mod.raid_newline_stats(df)
        self.assertEqual(stats["abstracts"]["human_has_newline_rate"], 1.0)
        self.assertEqual(stats["abstracts"]["human_mean_newlines"], 1.5)
        self.assertEqual(stats["abstracts"]["ai_has_newline_rate"], 0.5)
        self.assertEqual(stats["abstracts"]["ai_mean_newlines"], 0.5)
        self.assertIsNone(stats["solo"]["ai_has_newline_rate"])
        self.assertIsNone(stats["solo"]["ai_mean_newlines"])

    def test_summarize_overlaps_paired_shift_and_zero_or_all_flagged_json(self):
        df, scored, thresholds = _synthetic_frames()
        res = mod.summarize(df, scored, thresholds, overlap_skipped=None, raid_newlines={})
        json.dumps(res, allow_nan=False)

        self.assertEqual(res["raid_overlap_in_final_corpus"], 0)
        self.assertIsNone(res["raid_overlap_skipped_during_fetch"])
        # d1 flagged by all 3; d2 by rob; d3 by ppl+bino; d4 by rob.
        ov = res["detector_overlap_at_1pct_thr"]
        self.assertEqual(ov["any_1_of_3"], 4)
        self.assertEqual(ov["at_least_2_of_3"], 2)
        self.assertEqual(ov["all_3_of_3"], 1)
        self.assertEqual(ov["ppl_and_bino"], 2)

        # Paired differences: d1=-10, d2=-12, d3=-2, d4=-10 -> paired median = -10.0.
        # Unwrapped median = 4.75, wrapped median = -5.25 -> score delta = -10.0.
        # For pubmed_biomed: d3=(-2 -> -4, diff -2), d4=(4.5 -> -5.5, diff -10) -> paired median = -6.0.
        ab = res["distilroberta_newline_ablation"]
        self.assertEqual(ab["overall"]["median_paired_logit_shift"], -10.0)
        self.assertEqual(ab["by_domain"]["pubmed_biomed"]["median_paired_logit_shift"], -6.0)

        # 100% flagged edge case must set passed=None and stay valid JSON with allow_nan=False.
        low_thr = {
            k: {"thr_1pct_fpr": -999.0, "thr_5pct_fpr": -999.0} for k in thresholds
        }
        res_all = mod.summarize(df, scored, low_thr, overlap_skipped=1, raid_newlines={})
        json.dumps(res_all, allow_nan=False)
        self.assertIsNone(res_all["detectors"]["distilroberta"]["linguistic_means_flagged_vs_passed"]["passed"])

        # 0% flagged edge case must set flagged=None and stay valid JSON.
        high_thr = {
            k: {"thr_1pct_fpr": 999.0, "thr_5pct_fpr": 999.0} for k in thresholds
        }
        res_none = mod.summarize(df, scored, high_thr, overlap_skipped=0, raid_newlines={})
        json.dumps(res_none, allow_nan=False)
        self.assertIsNone(res_none["detectors"]["distilroberta"]["linguistic_means_flagged_vs_passed"]["flagged"])

    def test_summarize_rejects_mismatched_or_duplicate_ids(self):
        df, scored, thresholds = _synthetic_frames()
        with self.assertRaises(ValueError):
            mod.summarize(df.iloc[:3], scored, thresholds, None, {})
        dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            mod.summarize(dup_df, scored, thresholds, None, {})

    def test_fetch_pre2022_cache_validates_schema_counts_and_raid_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raid_p = tmp_path / "raid.jsonl"
            cache_p = tmp_path / "pre2022.jsonl"
            raid_p.write_text(json.dumps({"generation": "Overlap text here in RAID."}) + "\n", encoding="utf-8")

            ok_rows = [
                {"id": "p1", "source": "s", "domain": "pubmed_biomed", "primary_category": "biomed", "title": "t", "text": "Clean biomed text one."},
                {"id": "a1", "source": "s", "domain": "arxiv_cs", "primary_category": "cs.LG", "title": "t", "text": "Clean cs text one."},
                {"id": "n1", "source": "s", "domain": "arxiv_non_cs", "primary_category": "math.ST", "title": "t", "text": "Clean math text one."},
            ]
            cache_p.write_text("\n".join(json.dumps(r) for r in ok_rows) + "\n", encoding="utf-8")

            small_targets = {"pubmed_biomed": 1, "arxiv_cs": 1, "arxiv_non_cs": 1}
            with mock.patch.object(mod, "RAID_PATH", raid_p), mock.patch.object(mod, "DATA_OUT", cache_p), mock.patch.object(
                mod, "TARGET_COUNTS", small_targets
            ):
                loaded, skipped = mod.fetch_pre2022()
                self.assertEqual(len(loaded), 3)
                self.assertIsNone(skipped)

                # Inject RAID overlap into cache -> must raise ValueError.
                bad_rows = list(ok_rows)
                bad_rows[0] = {**bad_rows[0], "text": "Overlap text here in RAID."}
                cache_p.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    mod.fetch_pre2022()

    def test_score_pre2022_cache_handles_non_default_index_and_missing_wrapped_column(self):
        df, scored, _ = _synthetic_frames()
        # Add missing ppl feature columns to satisfy REQUIRED_SCORE_COLS.
        for col in ["std_nll", "burstiness", "mean_log_rank"]:
            scored[col] = 1.0
        sliced_df = df.iloc[[0, 2]].copy()  # non-contiguous index [0, 2]
        partial_cache = scored.iloc[[0, 2]].drop(columns=["distilroberta_wrapped78"]).reset_index(drop=True)

        with tempfile.TemporaryDirectory() as tmp:
            cache_p = Path(tmp) / "scores.parquet"
            partial_cache.to_parquet(cache_p, index=False)
            with mock.patch.object(mod, "SCORES_CACHE", cache_p), mock.patch.object(
                mod,
                "_score_roberta_pair",
                return_value=(np.array([5.5, -1.5]), np.array([-5.5, -4.5])),
            ) as pair_mock:
                out = mod.score_pre2022(sliced_df, ppl_clf=None)
                pair_mock.assert_called_once()
                self.assertEqual(list(out["id"]), ["d1", "d3"])
                self.assertEqual(list(out["distilroberta"]), [5.5, -1.5])
                self.assertEqual(list(out["distilroberta_wrapped78"]), [-5.5, -4.5])


if __name__ == "__main__":
    unittest.main()
