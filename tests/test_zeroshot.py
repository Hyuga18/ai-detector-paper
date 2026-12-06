"""Focused tests for unified zero-shot scoring (Binoculars, Fast-DetectGPT, Lastde) and AD-44 splits."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

import eval_zeroshot_scaling as ez
import zeroshot as zs


class _ToyCausalLM:
    """Deterministic tiny model producing position-dependent logits for batch-parity tests."""

    def __init__(self, vocab: int = 16, bias: float = 0.0):
        self.vocab = vocab
        self.bias = bias
        self.use_cache_flags: list[bool | None] = []
        self.scored_items: int = 0

    def __call__(self, input_ids, attention_mask=None, use_cache=None):
        self.use_cache_flags.append(use_cache)
        bsz, seq = input_ids.shape
        self.scored_items += bsz
        out = torch.zeros((bsz, seq, self.vocab), dtype=torch.float32)
        for b in range(bsz):
            for t in range(seq):
                tok = int(input_ids[b, t])
                # Predict next token deterministically from current token only (causal, mask-invariant).
                out[b, t, (tok + 1) % self.vocab] = 3.0 + self.bias
                out[b, t, (tok + 2) % self.vocab] = 1.0
        return type("Out", (), {"logits": out})()


class _ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, texts, return_tensors="pt", truncation=True, max_length=512, padding=True):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [[(ord(ch) % 15) + 1 for ch in t[:max_length]] for t in texts]
        max_l = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), max_l), dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class TestZeroShotPrimitives(unittest.TestCase):
    def test_fast_detect_analytic_separates_peaked_from_surprising_targets(self):
        torch.manual_seed(0)
        seq, vocab = 40, 32
        logits = torch.randn(seq, vocab)
        # Peaked ("AI-like"): choose argmax token at every step.
        peaked_targets = logits.argmax(dim=-1)
        # Surprising ("Human-like"): choose argmin token at every step.
        low_targets = logits.argmin(dim=-1)

        s_high = zs.fast_detect_analytic(logits, logits, peaked_targets)
        s_low = zs.fast_detect_analytic(logits, logits, low_targets)
        self.assertGreater(s_high, 2.0)
        self.assertLess(s_low, -2.0)

        # Handles vocab size mismatch cleanly.
        wider = torch.cat([logits, torch.zeros(seq, 5)], dim=-1)
        self.assertAlmostEqual(zs.fast_detect_analytic(wider, logits, peaked_targets), s_high, places=5)

    def test_fast_detect_analytic_handles_zero_variance_safely(self):
        # Uniform logits -> zero variance over vocabulary; must return finite 0.0, never NaN/Inf.
        uniform = torch.zeros(10, 8)
        targets = torch.zeros(10, dtype=torch.long)
        val = zs.fast_detect_analytic(uniform, uniform, targets)
        self.assertTrue(math.isfinite(val))
        self.assertEqual(val, 0.0)

    def test_multiscale_diversity_entropy_bounds_and_short_inputs(self):
        # Short sequence fallback stays finite in (0, 1].
        short_de = zs.multiscale_diversity_entropy(np.array([-1.0, -2.0, -1.5]))
        self.assertTrue(math.isfinite(short_de))
        self.assertGreater(short_de, 0.0)
        self.assertLessEqual(short_de, 1.0)

        # Constant sequence has zero variance after mean-centering and hits the std <= 1e-12 early return.
        const_seq = np.full(80, -1.5, dtype=np.float64)
        self.assertAlmostEqual(zs.multiscale_diversity_entropy(const_seq), 0.0, places=6)

        # Near-constant non-zero sequence (std ~ 5.85e-8) must stay low-entropy after unit-scaling, not return 1.0.
        near_const = np.full(80, -1.5, dtype=np.float64) + np.linspace(-1e-7, 1e-7, 80)
        de_near = zs.multiscale_diversity_entropy(near_const)
        self.assertTrue(math.isfinite(de_near))
        self.assertLess(de_near, 0.25)

        # Non-finite input propagates NaN instead of silently returning 1.0.
        with_nan = np.full(80, -1.5, dtype=np.float64)
        with_nan[10] = np.nan
        self.assertTrue(math.isnan(zs.multiscale_diversity_entropy(with_nan)))

        # Diverse random sequence has strictly positive Diversity Entropy <= 1.0.
        rng = np.random.default_rng(13)
        varied = -rng.uniform(0.1, 6.0, size=120)
        de_varied = zs.multiscale_diversity_entropy(varied)
        self.assertGreater(de_varied, 0.1)
        self.assertLessEqual(de_varied, 1.0)

    def test_score_logits_bundle_matches_reference_formulas_and_is_finite(self):
        torch.manual_seed(7)
        lo = torch.randn(30, 20)
        lp = lo + 0.5 * torch.randn(30, 20)
        target = torch.randint(0, 20, (30,))

        def _ref_fd(ref_logits: torch.Tensor, score_logits: torch.Tensor) -> float:
            p = ref_logits.float().softmax(-1)
            lp_s = score_logits.float().log_softmax(-1)
            ll = lp_s.gather(-1, target[:, None]).squeeze(-1)
            mu = (p * lp_s).sum(-1)
            var = (p * (lp_s - mu[:, None]).square()).sum(-1).clamp_min(0.0)
            return float((ll - mu).sum() / var.sum().sqrt())

        bundle = zs.score_logits_bundle(lo, lp, target)
        expected_log_ppl = torch.nn.functional.cross_entropy(lp, target)
        expected_x_ppl = -(lo.softmax(-1) * lp.log_softmax(-1)).sum(-1).mean()
        expected_bino = -float(expected_log_ppl / expected_x_ppl)
        expected_ll = lp.log_softmax(-1).gather(-1, target[:, None]).squeeze(-1).numpy().astype(np.float64)
        expected_mean_ll = float(expected_ll.mean())
        expected_mde = zs.multiscale_diversity_entropy(expected_ll)
        expected_fd_inst = _ref_fd(lp, lp)

        self.assertAlmostEqual(bundle["binoculars"], expected_bino, places=5)
        self.assertAlmostEqual(bundle["fast_detect_pair"], _ref_fd(lo, lp), places=5)
        self.assertAlmostEqual(bundle["fast_detect_base"], _ref_fd(lo, lo), places=5)
        self.assertAlmostEqual(bundle["fast_detect_inst"], expected_fd_inst, places=5)
        self.assertAlmostEqual(bundle["mean_ll_inst"], expected_mean_ll, places=5)
        self.assertAlmostEqual(bundle["agg_mde"], expected_mde, places=6)
        self.assertAlmostEqual(bundle["lastde_inst"], expected_mean_ll / (1.0 + expected_mde), places=5)
        self.assertAlmostEqual(bundle["lastde_plus"], expected_fd_inst / (1.0 + expected_mde), places=5)
        for k in zs.SCORE_COLS:
            self.assertIn(k, bundle)
            self.assertTrue(math.isfinite(bundle[k]), f"non-finite {k}={bundle[k]}")

    def test_logits_validation_rejects_clipped_target_and_shape_mismatch(self):
        lo = torch.randn(10, 12)
        lp = torch.randn(10, 8)
        bad_target = torch.tensor([0, 1, 8, 2, 3, 4, 5, 6, 7, 0], dtype=torch.long)
        with self.assertRaises(ValueError):
            zs.fast_detect_analytic(lo, lp, bad_target)
        with self.assertRaises(ValueError):
            zs.score_logits_bundle(lo, lp, bad_target)
        with self.assertRaises(ValueError):
            zs.score_logits_bundle(lo, torch.randn(9, 8), torch.zeros(10, dtype=torch.long))
        with self.assertRaises(ValueError):
            zs.score_logits_bundle(lo, lp, torch.tensor([-1] + [0] * 9, dtype=torch.long))

        empty = zs.score_logits_bundle(torch.zeros(0, 8), torch.zeros(0, 8), torch.zeros(0, dtype=torch.long))
        self.assertTrue(all(math.isnan(v) for v in empty.values()))

    def test_batched_scoring_matches_single_example_exactly(self):
        tok = _ToyTokenizer()
        obs = _ToyCausalLM(bias=0.0)
        perf = _ToyCausalLM(bias=0.4)
        texts = [
            "Short text here.",
            "A much longer sequence of characters to force real right-padding in the batch!",
            "Medium length text sample for parity.",
        ]
        single = zs.score_texts_with_pair(texts, tok, obs, perf, device="cpu", batch_size=1, max_length=64)
        batched = zs.score_texts_with_pair(texts, tok, obs, perf, device="cpu", batch_size=3, max_length=64)
        for col in zs.SCORE_COLS:
            np.testing.assert_allclose(batched[col].to_numpy(), single[col].to_numpy(), rtol=1e-5, atol=1e-5)

    def test_clopper_pearson_upper_matches_exact_zero_fp_formula(self):
        # For k=0, n=299, one-sided 95% upper bound is 1 - 0.05**(1/299) ~= 0.009968 <= 0.01.
        ub = ez.clopper_pearson_upper(0, 299, alpha=0.05)
        self.assertAlmostEqual(ub, 1.0 - 0.05 ** (1 / 299), places=6)
        self.assertLess(ub, 0.01)
        self.assertEqual(ez.clopper_pearson_upper(10, 10, alpha=0.05), 1.0)
        with self.assertRaises(ValueError):
            ez.clopper_pearson_upper(2, 1)
        for bad_alpha in (0.0, 1.0, -0.05, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                ez.clopper_pearson_upper(0, 10, alpha=bad_alpha)

    def test_group_split_raid_enforces_zero_source_id_leakage(self):
        rows = []
        for s in range(20):
            dom = ["abstracts", "books", "news"][s % 3]
            rows.append({"id": f"h{s}", "source_id": f"src{s}", "model": "human", "attack": "none", "domain": dom, "generation": "x " * 60})
            rows.append({"id": f"a{s}", "source_id": f"src{s}", "model": "gpt4", "attack": "none", "domain": dom, "generation": "y " * 60})
            rows.append({"id": f"p{s}", "source_id": f"src{s}", "model": "gpt4", "attack": "paraphrase", "domain": dom, "generation": "z " * 60})
        df = pd.DataFrame(rows)
        df["y"] = (df.model != "human").astype(int)
        cal, test, para, dropped = ez.group_split_raid(df, seed=13)

        self.assertEqual(len(set(cal.source_id) & set(test.source_id)), 0)
        self.assertEqual(len(set(cal.source_id) & set(para.source_id)), 0)
        self.assertEqual(dropped, int(df[df.attack == "paraphrase"].source_id.isin(cal.source_id).sum()))
        self.assertGreater(len(cal), 0)
        self.assertGreater(len(test), 0)

    def test_score_logits_bundle_chunked_matches_unchunked_exactly(self):
        torch.manual_seed(42)
        lo = torch.randn(53, 37)
        lp = lo + 0.35 * torch.randn(53, 37)
        target = torch.randint(0, 37, (53,))

        full = zs.score_logits_bundle(lo, lp, target, token_chunk_size=1024)
        chunked = zs.score_logits_bundle(lo, lp, target, token_chunk_size=7)
        for col in zs.SCORE_COLS:
            self.assertAlmostEqual(chunked[col], full[col], places=5, msg=f"mismatch on {col}")

    def test_score_texts_with_pair_disables_kv_cache_restores_padding_and_flags_short(self):
        tok = _ToyTokenizer()
        tok.padding_side = "left"
        obs = _ToyCausalLM(bias=0.0)
        perf = _ToyCausalLM(bias=0.3)
        zs.score_texts_with_pair(["hello world", "another document"], tok, obs, perf, device="cpu", batch_size=2)
        self.assertTrue(obs.use_cache_flags and all(flag is False for flag in obs.use_cache_flags))
        self.assertTrue(perf.use_cache_flags and all(flag is False for flag in perf.use_cache_flags))
        self.assertEqual(tok.padding_side, "left")

        short_obs = _ToyCausalLM(bias=0.0)
        short_df = zs.score_texts_with_pair(["", "x"], tok, short_obs, perf, device="cpu", batch_size=2)
        self.assertEqual(short_obs.scored_items, 0)
        self.assertTrue(np.isnan(short_df[list(zs.SCORE_COLS)].to_numpy()).all())

    def test_default_batch_size_for_scale_protects_mps_memory(self):
        self.assertEqual(ez.default_batch_size_for_scale("0.5b", "mps"), 4)
        self.assertEqual(ez.default_batch_size_for_scale("1.5b", "mps"), 1)
        self.assertEqual(ez.default_batch_size_for_scale("3b", "mps"), 1)

    def test_score_or_load_scale_resumes_from_partial_checkpoint_and_preserves_order(self):
        tok = _ToyTokenizer()
        obs = _ToyCausalLM(bias=0.0)
        perf = _ToyCausalLM(bias=0.4)
        doc_ids = ["d0", "d1", "d2", "d3", "d4"]
        texts = [
            "Short one.",
            "A much longer sequence of words to test sorting and ordering.",
            "Medium text sample here.",
            "Tiny.",
            "Another reasonably long document for checkpoint verification!",
        ]
        expected = zs.score_texts_with_pair(texts, tok, obs, perf, device="cpu", batch_size=1, max_length=64)
        expected.insert(0, "id", doc_ids)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_dir = tmp_root / "data"
            data_dir.mkdir()
            # Pre-seed partial checkpoint with 2 valid docs out of order, 1 stale ID, and 1 non-finite row.
            partial = pd.concat(
                [
                    expected.iloc[[3, 1]],
                    pd.DataFrame([{"id": "stale_id", **{c: 0.0 for c in zs.SCORE_COLS}}]),
                    pd.DataFrame([{"id": "d0", **{c: float("nan") for c in zs.SCORE_COLS}}]),
                ],
                ignore_index=True,
            )
            ckpt_path = data_dir / "zeroshot_1.5b_scores.partial.parquet"
            partial.to_parquet(ckpt_path, index=False)
            ckpt_meta = ez._build_provenance(
                "1.5b", "float32", 64, ez.compute_corpus_sha256(doc_ids, texts), len(doc_ids)
            )
            ez._meta_path(ckpt_path).write_text(json.dumps(ckpt_meta), encoding="utf-8")

            obs_resume = _ToyCausalLM(bias=0.0)
            perf_resume = _ToyCausalLM(bias=0.4)

            def _fake_model_load(model_id, dtype=None):
                m = obs_resume if model_id == ez.MODEL_PAIRS["1.5b"][0] else perf_resume
                m.to = lambda _dev: m
                m.eval = lambda: m
                return m

            with (
                mock.patch.object(ez, "ROOT", tmp_root),
                mock.patch.object(ez, "DEVICE", "cpu"),
                mock.patch.object(ez.AutoTokenizer, "from_pretrained", return_value=tok),
                mock.patch.object(ez.AutoModelForCausalLM, "from_pretrained", side_effect=_fake_model_load),
            ):
                resumed, elapsed, dtype_name = ez.score_or_load_scale(
                    "1.5b", doc_ids, texts, batch_size=1, max_length=64, checkpoint_every=2
                )

                # Should have scored only the 3 missing docs (d0 had NaN, d2, d4).
                self.assertEqual(obs_resume.scored_items, 3)
                self.assertEqual(perf_resume.scored_items, 3)
                self.assertIsNone(elapsed)
                self.assertEqual(dtype_name, "float32")
                self.assertEqual(resumed["id"].tolist(), doc_ids)
                for col in zs.SCORE_COLS:
                    np.testing.assert_allclose(resumed[col].to_numpy(), expected[col].to_numpy(), rtol=1e-5, atol=1e-5)

                cache_path = data_dir / "zeroshot_1.5b_scores.parquet"
                self.assertTrue(cache_path.exists())
                self.assertTrue(ez._meta_path(cache_path).exists())
                self.assertFalse(ckpt_path.exists())
                self.assertFalse(ez._meta_path(ckpt_path).exists())

                # Finalized cache recorded as float16 loads cleanly on CPU and preserves its recorded dtype.
                meta_f16 = json.loads(ez._meta_path(cache_path).read_text(encoding="utf-8"))
                meta_f16["dtype"] = "float16"
                ez._meta_path(cache_path).write_text(json.dumps(meta_f16), encoding="utf-8")
                cached_df, cached_elapsed, cached_dtype = ez.score_or_load_scale(
                    "1.5b", doc_ids, texts, batch_size=1, max_length=64
                )
                self.assertEqual(obs_resume.scored_items, 3)
                self.assertIsNone(cached_elapsed)
                self.assertEqual(cached_dtype, "float16")
                self.assertEqual(cached_df["id"].tolist(), doc_ids)

                # Changing max_length invalidates cache provenance and triggers full re-score.
                _, _, rescored_dtype = ez.score_or_load_scale(
                    "1.5b", doc_ids, texts, batch_size=1, max_length=32
                )
                self.assertEqual(obs_resume.scored_items, 8)
                self.assertEqual(rescored_dtype, "float32")

    def test_score_or_load_scale_validation_and_mismatched_checkpoint_dtype(self):
        with self.assertRaises(ValueError):
            ez.score_or_load_scale("../escape", ["a"], ["hello world"])
        with self.assertRaises(ValueError):
            ez.score_or_load_scale("0.5b", ["dup", "dup"], ["hello", "world"])
        with self.assertRaises(ValueError):
            ez.score_or_load_scale("0.5b", ["a"], ["hello"], max_length=1)

        tok = _ToyTokenizer()
        obs = _ToyCausalLM()
        perf = _ToyCausalLM(bias=0.2)
        doc_ids = ["d0", "d1"]
        texts = ["first text", "second text"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_dir = tmp_root / "data"
            data_dir.mkdir()
            ckpt_path = data_dir / "zeroshot_0.5b_scores.partial.parquet"
            pd.DataFrame([{"id": "d0", **{c: 0.0 for c in zs.SCORE_COLS}}]).to_parquet(ckpt_path, index=False)
            wrong_dtype_meta = ez._build_provenance(
                "0.5b", "float16", 64, ez.compute_corpus_sha256(doc_ids, texts), len(doc_ids)
            )
            ez._meta_path(ckpt_path).write_text(json.dumps(wrong_dtype_meta), encoding="utf-8")

            def _fake_load(model_id, dtype=None):
                m = obs if model_id == ez.MODEL_PAIRS["0.5b"][0] else perf
                m.to = lambda _dev: m
                m.eval = lambda: m
                return m

            with (
                mock.patch.object(ez, "ROOT", tmp_root),
                mock.patch.object(ez, "DEVICE", "cpu"),
                mock.patch.object(ez.AutoTokenizer, "from_pretrained", return_value=tok),
                mock.patch.object(ez.AutoModelForCausalLM, "from_pretrained", side_effect=_fake_load),
            ):
                _, elapsed, dtype_name = ez.score_or_load_scale("0.5b", doc_ids, texts, max_length=64)
            # Mismatched checkpoint dtype must not be resumed; both docs are re-scored cleanly.
            self.assertEqual(obs.scored_items, 2)
            self.assertIsNotNone(elapsed)
            self.assertEqual(dtype_name, "float32")

    def test_evaluate_scale_freezes_cal_thresholds_and_rejects_duplicate_ids(self):
        cal = pd.DataFrame(
            [
                {"id": f"ch{i}", "y": 0, "domain": "abstracts", "model": "human"}
                for i in range(10)
            ]
            + [
                {"id": f"ca{i}", "y": 1, "domain": "abstracts", "model": "gpt4"}
                for i in range(10)
            ]
        )
        test = pd.DataFrame(
            [
                {"id": "th0", "y": 0, "domain": "abstracts", "model": "human"},
                {"id": "th1", "y": 0, "domain": "news", "model": "human"},
                {"id": "ta0", "y": 1, "domain": "abstracts", "model": "gpt4"},
                {"id": "ta1", "y": 1, "domain": "news", "model": "chatgpt"},
            ]
        )
        para = pd.DataFrame(
            [
                {"id": "ph0", "y": 0, "domain": "abstracts", "model": "human"},
                {"id": "pa0", "y": 1, "domain": "abstracts", "model": "gpt4"},
            ]
        )
        pre2022 = pd.DataFrame(
            [
                {"id": "o0", "domain": "arxiv_cs"},
                {"id": "o1", "domain": "arxiv_cs"},
                {"id": "o2", "domain": "pubmed_biomed"},
            ]
        )
        # Cal humans sit in [-2.0, -1.1], so exact <=1% cal FPR freezes thr_1pct > -1.1 (at ca0 = 0.0).
        score_map = {f"ch{i}": -2.0 + 0.1 * i for i in range(10)}
        score_map.update({f"ca{i}": 0.0 + 0.1 * i for i in range(10)})
        score_map.update({"th0": -1.5, "th1": 0.5, "ta0": 0.2, "ta1": 0.8})
        score_map.update({"ph0": -0.5, "pa0": 0.6})
        score_map.update({"o0": -1.2, "o1": 0.1, "o2": -0.9})
        scores_df = pd.DataFrame(
            [{"id": doc_id, **{c: val for c in zs.SCORE_COLS}} for doc_id, val in score_map.items()]
        )

        out = ez.evaluate_scale("0.5b", scores_df, cal, test, para, pre2022, 12.3, dtype="float16")
        self.assertEqual(out["dtype"], "float16")
        self.assertEqual(out["elapsed_seconds"], 12.3)
        bino = out["statistics"]["binoculars"]
        # th1 (0.5) >= 0.0 is flagged (1/2 = 0.5), proving threshold was frozen on cal, not test.
        self.assertEqual(bino["clean_test"]["fpr_at_cal_1pct_thr"], 0.5)
        self.assertEqual(bino["clean_test"]["tpr_at_cal_1pct_thr"], 1.0)
        self.assertEqual(bino["paraphrase_test"]["ai_recall_at_cal_1pct_thr"], 1.0)
        self.assertEqual(bino["paraphrase_test"]["human_flagged_at_cal_1pct_thr"], 0.0)
        self.assertEqual(bino["pre2022_human_ood"]["flagged_at_cal_1pct_thr"], 1)
        self.assertAlmostEqual(
            bino["pre2022_human_ood"]["fpr_cp_95_upper"],
            round(ez.clopper_pearson_upper(1, 3), 4),
        )

        dup_scores = pd.concat([scores_df, scores_df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            ez.evaluate_scale("0.5b", dup_scores, cal, test, para, pre2022, None)


if __name__ == "__main__":
    unittest.main()
