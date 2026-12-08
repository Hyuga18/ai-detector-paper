"""Offline tests for generate_ai_eval.py: prompt building, record schema, resume, and the no-key path."""
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd

import generate_ai_eval as gae


def _pool() -> pd.DataFrame:
    rows = []
    for i in range(6):
        rows.append(
            {
                "id": f"ell:{i}",
                "stratum": "student_l2",
                "domain": "ellipse_ell",
                "primary_category": None,
                "split": "locked_ood_test",
                "prompt": "Cell phones in classrooms" if i % 2 else "Being busy",
                "clean_text": ("I think students should have phones. " * 40).strip(),
                "word_count": 240,
            }
        )
        rows.append(
            {
                "id": f"pub:{i}",
                "stratum": "academic_stem",
                "domain": "pubmed_biomed",
                "primary_category": "biomed",
                "split": "locked_ood_test",
                "prompt": None,
                "clean_text": "We studied tuberculosis burden in Bangladesh. " + "Data were reviewed. " * 80,
                "word_count": 170,
            }
        )
    # Calibration rows and short rows must never be used as generation sources.
    rows.append({**rows[0], "id": "ell:cal", "split": "cal"})
    rows.append({**rows[0], "id": "ell:short", "word_count": 90})
    return pd.DataFrame(rows)


class TestBuildJobs(unittest.TestCase):
    def test_jobs_cover_four_cells_from_locked_ood_150plus_only(self) -> None:
        jobs = gae.build_jobs(_pool(), n_per_cell=4, seed=13)
        cells = sorted({j["cell"] for j in jobs})
        self.assertEqual(cells, sorted(gae.CELLS))
        for cell in gae.CELLS:
            self.assertEqual(sum(j["cell"] == cell for j in jobs), 4)
        sources = {j["source_human_id"] for j in jobs}
        self.assertNotIn("ell:cal", sources)
        self.assertNotIn("ell:short", sources)
        self.assertEqual(len({j["id"] for j in jobs}), len(jobs))
        # Deterministic for the same seed.
        self.assertEqual(jobs, gae.build_jobs(_pool(), n_per_cell=4, seed=13))

    def test_prompts_carry_topic_target_length_and_style(self) -> None:
        jobs = {j["cell"]: j for j in gae.build_jobs(_pool(), n_per_cell=1, seed=13)}
        plain = jobs["ellipse_plain"]
        ell = jobs["ellipse_ell_style"]
        self.assertIn(plain["ellipse_prompt"], plain["prompt"])
        self.assertIn(str(plain["target_words"]), plain["prompt"])
        self.assertIn("grade 8-12 English-language-learner", ell["prompt"])
        self.assertNotIn("English-language-learner", plain["prompt"])
        self.assertIn("tuberculosis", jobs["academic_abstract"]["prompt"])
        polish = jobs["ellipse_polished_human"]
        self.assertIn("Fix the grammar and improve the clarity", polish["prompt"])
        self.assertIn("I think students should have phones.", polish["prompt"])
        self.assertEqual(polish["label"], "ai_polished_human")
        self.assertEqual(plain["label"], "ai_generated")
        self.assertEqual(jobs["academic_abstract"]["stratum"], "academic_stem")
        self.assertEqual(plain["stratum"], "student_l2")


class TestRecordsAndResume(unittest.TestCase):
    def test_record_schema_has_provenance(self) -> None:
        job = gae.build_jobs(_pool(), n_per_cell=1, seed=13)[0]
        rec = gae.make_record(job, "Generated text here.", model="m-1", temperature=1.0, generated_at="2026-12-08T00:00:00Z")
        for key in gae.RECORD_KEYS:
            self.assertIn(key, rec)
        self.assertEqual(rec["model"], "m-1")
        self.assertEqual(rec["temperature"], 1.0)
        self.assertEqual(rec["text"], "Generated text here.")

    def test_completed_ids_skip_existing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.jsonl"
            self.assertEqual(gae.completed_ids(out), set())
            out.write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}) + "\n{broken", encoding="utf-8")
            self.assertEqual(gae.completed_ids(out), {"a", "b"})


class TestTornLinesAndJobRunner(unittest.TestCase):
    def test_append_after_torn_line_keeps_every_record_parseable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.jsonl"
            out.write_text(json.dumps({"id": "a"}) + "\n" + '{"id": "b", "te', encoding="utf-8")
            gae.truncate_torn_tail(out)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": "c"}) + "\n")
            lines = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(x)["id"] for x in lines], ["a", "c"])
            gae.truncate_torn_tail(Path(tmp) / "missing.jsonl")  # no-op

    def test_runner_writes_successes_skips_non_stop_and_stops_after_error(self) -> None:
        jobs = [j for j in gae.build_jobs(_pool(), n_per_cell=2, seed=13)]

        class Quota(Exception):
            code = 429

        def fake_generate(job):
            if job["id"] == jobs[2]["id"]:
                raise Quota("quota")
            reason = "MAX_TOKENS" if job["id"] == jobs[1]["id"] else "STOP"
            return job, "text for " + job["id"], "m-v", reason

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.jsonl"
            code = gae.run_jobs(jobs[:4], fake_generate, out, workers=1, model="m", temperature=1.0)
            self.assertEqual(code, 1)
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
            ids = [r["id"] for r in rows]
            self.assertIn(jobs[0]["id"], ids)
            self.assertNotIn(jobs[1]["id"], ids)  # truncated output is not kept
            self.assertNotIn(jobs[2]["id"], ids)
            self.assertTrue(all(r["finish_reason"] == "STOP" for r in rows))
            self.assertEqual(gae.run_jobs([jobs[5]], fake_generate, out, workers=1, model="m", temperature=1.0), 0)

    def test_eval_loader_skips_bad_lines(self) -> None:
        import eval_calibration as ec

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.jsonl"
            rec = {"id": "g1", "text": "Hello world. " * 100, "stratum": "student_l2"}
            out.write_text(json.dumps(rec) + "\n{torn\n", encoding="utf-8")
            df = ec.load_gemini_eval(out)
            self.assertEqual(df["id"].tolist(), ["g1"])
            self.assertEqual(int(df["word_count"].iloc[0]), 200)


class TestNoKey(unittest.TestCase):
    def test_no_key_exits_cleanly_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), redirect_stdout(buf):
                code = gae.main(["--out", str(out), "--env-file", str(Path(tmp) / "missing.env")])
            self.assertEqual(code, 0)
            self.assertFalse(out.exists())
            self.assertIn("GEMINI_API_KEY", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
