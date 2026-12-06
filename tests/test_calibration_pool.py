"""Focused unit tests for AD-14 expanded RAID + calibrated human pool builder."""
import csv
import io
import unittest
from unittest import mock

import build_calibration_pool as bcp


class TestMinHashAndDedup(unittest.TestCase):
    def test_word_shingles_and_minhash_detect_near_duplicate_and_ignore_distinct(self):
        base = (
            "The randomized controlled trial evaluated twenty four patients receiving "
            "daily oral therapy across three academic medical centers between january "
            "and november with blinded clinical endpoints and complete follow up data "
            "collected by independent hospital statisticians."
        )
        # Near-duplicate: minor edits (~85% 5-shingle Jaccard overlap).
        near = base.replace("twenty four", "twenty five").replace("hospital", "university")
        distinct = (
            "Volcanic basalt formations along the northern coastline exhibit columnar "
            "jointing shaped by slow thermal contraction during ancient lava cooling "
            "episodes recorded in coastal geological surveys across the archipelago."
        )
        pairs = bcp.find_near_duplicates(
            ["d_base", "d_near", "d_dist"],
            [base, near, distinct],
            threshold=0.50,
            seed=13,
        )
        pair_keys = {(a, b) for a, b, _ in pairs}
        self.assertIn(("d_base", "d_near"), pair_keys)
        self.assertNotIn(("d_base", "d_dist"), pair_keys)
        self.assertNotIn(("d_near", "d_dist"), pair_keys)
        for _, _, jac in pairs:
            self.assertGreaterEqual(jac, 0.50)
            self.assertLessEqual(jac, 1.0)

    def test_deduplicate_against_reference_drops_ref_and_internal_duplicates(self):
        ref = (
            "Recent advances in transformer architectures enable long context reasoning "
            "across scientific abstracts while reducing memory overhead during batched "
            "autoregressive inference on consumer accelerators and modest workstations."
        )
        near_ref = ref.replace("consumer accelerators", "desktop accelerators")
        unique_a = (
            "Marine biologists monitored kelp forest regeneration after seasonal storms "
            "along rocky reefs using underwater photogrammetry transects and diver logs "
            "spanning forty coastal monitoring stations throughout the summer season."
        )
        dup_a = unique_a.replace("forty coastal", "forty one coastal")
        unique_b = (
            "Municipal water utilities reduced distribution leakage through acoustic "
            "sensor networks installed near aging cast iron junctions and automated "
            "pressure valves operated during overnight low demand intervals."
        )
        cands = [
            {"id": "c_ref", "clean_text": near_ref},
            {"id": "c_a1", "clean_text": unique_a},
            {"id": "c_a2", "clean_text": dup_a},
            {"id": "c_b", "clean_text": unique_b},
        ]
        kept, drop_ref, drop_int = bcp.deduplicate_against_reference(cands, [ref], threshold=0.50, seed=13)
        self.assertEqual([r["id"] for r in kept], ["c_a1", "c_b"])
        self.assertEqual(drop_ref, 1)
        self.assertEqual(drop_int, 1)

    def test_find_near_duplicates_validation(self):
        with self.assertRaises(ValueError):
            bcp.find_near_duplicates(["a"], ["x", "y"])
        with self.assertRaises(ValueError):
            bcp.find_near_duplicates(["a", "a"], ["x", "y"])
        with self.assertRaises(ValueError):
            bcp.find_near_duplicates(["a"], ["x"], threshold=1.5)
        with self.assertRaises(ValueError):
            bcp.find_near_duplicates(["a"], ["x"], num_perm=10, num_bands=3)

        # Short (<= 5 words) and empty texts stay safe and match exact duplicates.
        self.assertEqual(bcp.word_shingles(""), set())
        self.assertEqual(len(bcp.word_shingles("three short words", k=5)), 1)
        short_pairs = bcp.find_near_duplicates(["s1", "s2"], ["three short words", "three short words"])
        self.assertEqual(short_pairs, [("s1", "s2", 1.0)])


class TestCleaningAndParsing(unittest.TestCase):
    def test_parse_arxiv_year_month_and_length_bin(self):
        self.assertEqual(bcp.parse_arxiv_year_month("1701.04592"), (2017, 1))
        self.assertEqual(bcp.parse_arxiv_year_month("2112.15224v2"), (2021, 12))
        self.assertEqual(bcp.parse_arxiv_year_month("2210.00001"), (2022, 10))
        self.assertIsNone(bcp.parse_arxiv_year_month("2211.00001"))
        self.assertIsNone(bcp.parse_arxiv_year_month("astro-ph/0112478"))

        self.assertEqual(bcp.length_bin(80), "under_150")
        self.assertEqual(bcp.length_bin(149), "under_150")
        self.assertEqual(bcp.length_bin(150), "150_299")
        self.assertEqual(bcp.length_bin(299), "150_299")
        self.assertEqual(bcp.length_bin(300), "300_plus")

    def test_clean_and_filter_ellipse_rejects_short_and_anon_placeholders(self):
        good = " ".join(f"word{i}" for i in range(95)) + "."
        cleaned = bcp.clean_and_filter_ellipse_text(good, min_words=80)
        self.assertIsNotNone(cleaned)
        txt, meta = cleaned
        self.assertEqual(meta["word_count"], 95)
        self.assertFalse(meta["hygiene_notice"])
        self.assertTrue(txt.endswith("."))

        # Rejects short essays and raw anonymization placeholders (including zero-width-split tags).
        self.assertIsNone(bcp.clean_and_filter_ellipse_text("Too short essay.", min_words=80))
        self.assertIsNone(bcp.clean_and_filter_ellipse_text(good + " Hello @PERSON1.", min_words=80))
        self.assertIsNone(bcp.clean_and_filter_ellipse_text(good + " At Generic_School today.", min_words=80))
        self.assertIsNone(bcp.clean_and_filter_ellipse_text(good + " Signed STUDENT_NAME.", min_words=80))
        _, split_reason = bcp._clean_ellipse_with_reason(good + " Signed STUDENT\u200b_NAME.", min_words=80)
        self.assertEqual(split_reason, "anon")

    def test_apply_step0_hygiene_preserves_paragraph_breaks_and_unwraps_single_newlines(self):
        raw = "First line wrapped\nacross two lines.\n\nSecond paragraph stays split."
        cleaned, meta = bcp.apply_step0_hygiene(raw)
        self.assertIn("\n\n", cleaned)
        self.assertEqual(cleaned, "First line wrapped across two lines.\n\nSecond paragraph stays split.")
        self.assertEqual(meta["word_count"], 10)

    def test_parse_raid_csv_chunk_handles_multiline_quoted_generations_and_truncation(self):
        buf = io.StringIO()
        writer = csv.writer(buf)
        u1 = "11111111-1111-1111-1111-111111111111"
        u2 = "22222222-2222-2222-2222-222222222222"
        u3 = "33333333-3333-3333-3333-333333333333"
        writer.writerow([u1, "adv1", "src1", "human", "none", "no", "none", "reddit", "T1", "P1", "Line A\nLine B, quoted"])
        writer.writerow([u2, "adv2", "src2", "gpt4", "sampling", "no", "synonym", "wiki", "T2", "P2", "Second complete row"])
        writer.writerow([u3, "adv3", "src3", "chatgpt", "greedy", "no", "paraphrase", "reviews", "T3", "P3", "Truncated tail"])
        raw = ("partial prefix garbage,col\n" + buf.getvalue()[:-12]).encode("utf-8")

        parsed = bcp.parse_raid_csv_chunk(raw)
        # First two full rows kept; truncated final row dropped safely.
        self.assertEqual([r["id"] for r in parsed], [u1, u2])
        self.assertEqual(parsed[0]["generation"], "Line A\nLine B, quoted")
        self.assertEqual(parsed[1]["domain"], "wiki")
        self.assertEqual(parsed[1]["attack"], "synonym")

        # Mid-file EOF chunk starting at byte 0 of a UUID without at_line_start skips the unaligned row.
        eof_buf = io.StringIO()
        w2 = csv.writer(eof_buf)
        w2.writerow([u1, "adv1", "src1", "human", "none", "no", "none", "reddit", "T1", "P1", "Unaligned first"])
        w2.writerow([u2, "adv2", "", "human", "none", "no", "none", "reddit", "T2", "P2", "Empty source_id"])
        w2.writerow([u3, "adv3", "src3", "gpt4", "greedy", "no", "none", "wiki", "T3", "P3", "Valid EOF row"])
        eof_bytes = eof_buf.getvalue().encode("utf-8")
        self.assertEqual([r["id"] for r in bcp.parse_raid_csv_chunk(eof_bytes, is_eof=True)], [u3])
        self.assertEqual([r["id"] for r in bcp.parse_raid_csv_chunk(eof_bytes, at_line_start=True, is_eof=True)], [u1, u3])

    def test_http_request_enforces_https_and_206_byte_cap(self):
        with self.assertRaisesRegex(ValueError, "https://"):
            bcp._http_request("http://example.com/train.csv")
        with self.assertRaisesRegex(ValueError, "https://"):
            bcp._http_request("file:///etc/passwd")

        class _FakeResp:
            def __init__(self, status: int, data: bytes):
                self.status = status
                self._data = data
                self.headers = {}
                self.read_arg = None

            def read(self, n: int = -1) -> bytes:
                self.read_arg = n
                return self._data[:n] if n >= 0 else self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        resp_200 = _FakeResp(200, b"full-file-payload")
        with mock.patch("urllib.request.urlopen", return_value=resp_200):
            with self.assertRaisesRegex(RuntimeError, "206 Partial Content"):
                bcp._http_request("https://example.com/train.csv", byte_range=(0, 9))

        resp_206 = _FakeResp(206, b"0123456789EXTRA")
        with mock.patch("urllib.request.urlopen", return_value=resp_206):
            body, _ = bcp._http_request("https://example.com/train.csv", byte_range=(10, 19))
        self.assertEqual(resp_206.read_arg, 10)
        self.assertEqual(body, b"0123456789")


class TestSplittingAndInvariants(unittest.TestCase):
    def test_split_by_prompt_budget_enforces_zero_prompt_overlap(self):
        rows = []
        for p in range(10):
            for i in range(15):
                rows.append(
                    {
                        "id": f"e_{p}_{i}",
                        "group_id": f"prompt:P{p}",
                        "prompt": f"P{p}",
                        "clean_text": f"unique essay text prompt {p} sample {i} " * 10,
                    }
                )
        cal, ood = bcp.split_by_prompt_budget(rows, cal_target=70, ood_target=30, seed=13)
        self.assertEqual(len(cal), 70)
        self.assertEqual(len(ood), 30)
        self.assertEqual(set(r["prompt"] for r in cal) & set(r["prompt"] for r in ood), set())
        self.assertEqual(set(r["id"] for r in cal) & set(r["id"] for r in ood), set())

        # Case/whitespace variants normalize into the same prompt group and None raises ValueError.
        mixed_rows = [
            {"id": f"m{i}", "prompt": ("School Uniforms" if i % 2 == 0 else "  school   uniforms "), "clean_text": f"t{i}"}
            for i in range(6)
        ] + [{"id": f"o{i}", "prompt": "Other Prompt", "clean_text": f"o{i}"} for i in range(4)]
        mc, mo = bcp.split_by_prompt_budget(mixed_rows, cal_target=4, ood_target=2, seed=13)
        self.assertEqual(
            {bcp._normalize_prompt(r["prompt"]) for r in mc} & {bcp._normalize_prompt(r["prompt"]) for r in mo},
            set(),
        )
        with self.assertRaisesRegex(ValueError, "missing a valid string prompt"):
            bcp.split_by_prompt_budget([{"id": "bad", "prompt": None}], cal_target=1, ood_target=1)

    def test_drop_cross_split_raid_near_dups_keeps_same_split_and_eval_pair(self):
        base = " ".join(f"alpha{i}" for i in range(60))
        near = base.replace("alpha10", "beta10")
        rows = [
            {"id": "tr_clean", "split": "train", "clean_text": base},
            {"id": "tr_syn", "split": "train", "clean_text": near},
            {"id": "vc_leak", "split": "val_cal", "clean_text": near},
            {"id": "te_doc", "split": "test", "clean_text": " ".join(f"gamma{i}" for i in range(60))},
            {"id": "pa_doc", "split": "paraphrase_test", "clean_text": " ".join(f"gamma{i}" for i in range(60))},
        ]
        kept, dropped = bcp._drop_cross_split_raid_near_dups(rows, threshold=0.50, seed=13)
        self.assertEqual(dropped, 1)
        self.assertEqual([r["id"] for r in kept], ["tr_clean", "tr_syn", "te_doc", "pa_doc"])

    def test_split_raid_and_verify_invariants_catch_leakage_and_pass_clean(self):
        def _unique_text(tag: int) -> str:
            # Distinct vocabulary tokens so no accidental 5-shingle overlap occurs.
            return " ".join(f"tok{tag}_{j}" for j in range(90))

        cal_pool = [
            {
                "id": f"gen_cal_{i}",
                "stratum": "general",
                "split": "cal",
                "source": "liamdugan/raid",
                "domain": "books",
                "group_id": f"raid_src_res_{i}",
                "clean_text": _unique_text(i),
                "word_count": 90,
                "length_bin": "under_150",
                "hygiene_anomaly_count": 0,
                "hygiene_notice": False,
            }
            for i in range(4)
        ] + [
            {
                "id": f"acad_ood_{i}",
                "stratum": "academic_stem",
                "split": "locked_ood_test",
                "source": "gfissore/arxiv-abstracts-2021",
                "domain": "arxiv_cs",
                "group_id": f"arxiv:2001.0000{i}",
                "clean_text": _unique_text(100 + i),
                "word_count": 90,
                "length_bin": "under_150",
                "hygiene_anomaly_count": 0,
                "hygiene_notice": False,
            }
            for i in range(4)
        ] + [
            {
                "id": "stu_cal_0",
                "stratum": "student_l2",
                "split": "cal",
                "source": "scrosseye/ELLIPSE-Corpus",
                "domain": "ellipse_ell",
                "group_id": "ellipse_prompt:A",
                "prompt": "A",
                "clean_text": _unique_text(200),
                "word_count": 90,
                "length_bin": "under_150",
                "hygiene_anomaly_count": 0,
                "hygiene_notice": False,
            },
            {
                "id": "stu_ood_0",
                "stratum": "student_l2",
                "split": "locked_ood_test",
                "source": "scrosseye/ELLIPSE-Corpus",
                "domain": "ellipse_ell",
                "group_id": "ellipse_prompt:B",
                "prompt": "B",
                "clean_text": _unique_text(201),
                "word_count": 90,
                "length_bin": "under_150",
                "hygiene_anomaly_count": 0,
                "hygiene_notice": False,
            },
        ]

        raw_raid = []
        # Include 1 row with a reserved source_id to confirm it gets excluded.
        raw_raid.append(
            {
                "id": "r_reserved",
                "source_id": "raid_src_res_0",
                "model": "gpt4",
                "attack": "none",
                "domain": "books",
                "clean_text": _unique_text(999),
                "word_count": 90,
                "length_bin": "under_150",
                "hygiene_anomaly_count": 0,
                "hygiene_notice": False,
            }
        )
        for s in range(25):
            raw_raid.append(
                {
                    "id": f"rh_{s}",
                    "source_id": f"src_{s}",
                    "model": "human",
                    "attack": "none",
                    "domain": "abstracts" if s % 2 == 0 else "news",
                    "clean_text": _unique_text(300 + s),
                    "word_count": 90,
                    "length_bin": "under_150",
                    "hygiene_anomaly_count": 0,
                    "hygiene_notice": False,
                }
            )
            raw_raid.append(
                {
                    "id": f"ra_{s}",
                    "source_id": f"src_{s}",
                    "model": "gpt4",
                    "attack": "synonym",
                    "domain": "abstracts" if s % 2 == 0 else "news",
                    "clean_text": _unique_text(400 + s),
                    "word_count": 90,
                    "length_bin": "under_150",
                    "hygiene_anomaly_count": 0,
                    "hygiene_notice": False,
                }
            )
            raw_raid.append(
                {
                    "id": f"rp_{s}",
                    "source_id": f"src_{s}",
                    "model": "gpt4",
                    "attack": "paraphrase",
                    "domain": "abstracts" if s % 2 == 0 else "news",
                    "clean_text": _unique_text(500 + s),
                    "word_count": 90,
                    "length_bin": "under_150",
                    "hygiene_anomaly_count": 0,
                    "hygiene_notice": False,
                }
            )

        reserved = {r["group_id"] for r in cal_pool if r["stratum"] == "general"}
        raid_split, drop_stats = bcp.split_raid_by_source_id(raw_raid, reserved_source_ids=reserved, seed=13)
        self.assertEqual(drop_stats["dropped_reserved_source_overlap"], 1)
        self.assertNotIn("r_reserved", {r["id"] for r in raid_split})
        self.assertTrue(
            all(r["split"] == "paraphrase_test" for r in raid_split if r["attack"] == "paraphrase")
        )

        report = bcp.verify_pool_invariants(cal_pool, raid_split, legacy_raid_texts=[_unique_text(800)])
        self.assertEqual(report["cross_split_source_overlaps"], 0)
        self.assertEqual(report["cross_split_near_duplicates"], 0)
        self.assertEqual(report["academic_vs_raid_near_duplicates"], 0)
        self.assertEqual(report["ellipse_prompt_overlap"], 0)

        # Inject a near-duplicate between academic_stem and a RAID abstract -> must fail hard.
        bad_raid = [dict(r) for r in raid_split]
        bad_raid[0]["clean_text"] = cal_pool[4]["clean_text"]
        with self.assertRaisesRegex(ValueError, "cross-split near-duplicate"):
            bcp.verify_pool_invariants(cal_pool, bad_raid)

        # Inject a case/whitespace-variant shared ELLIPSE prompt with distinct group_id -> hits prompt check directly.
        bad_pool = [dict(r) for r in cal_pool]
        bad_pool[-1]["prompt"] = "  a "
        bad_pool[-1]["group_id"] = "ellipse_prompt:distinct_group"
        with self.assertRaisesRegex(ValueError, "ELLIPSE prompt leakage"):
            bcp.verify_pool_invariants(bad_pool, raid_split)

        # Inject a paraphrase row into train -> must fail hard.
        bad_para = [dict(r) for r in raid_split]
        bad_para.append({**bad_para[0], "id": "leaked_para", "attack": "paraphrase", "split": "train"})
        with self.assertRaisesRegex(ValueError, "paraphrase row leaked"):
            bcp.verify_pool_invariants(cal_pool, bad_para)

        # Legacy RAID text overlapping academic_stem -> must fail hard.
        with self.assertRaisesRegex(ValueError, "legacy raid_sample.jsonl"):
            bcp.verify_pool_invariants(cal_pool, raid_split, legacy_raid_texts=[cal_pool[4]["clean_text"]])


if __name__ == "__main__":
    unittest.main()
