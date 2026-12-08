"""Task 6 reproducibility tests: pinned dataset revisions and README table vs results/*.json parity."""
import json
from pathlib import Path
import re
import unittest
from unittest import mock

import build_calibration_pool as bcp
import eval_pre2022_human as ep22
import fetch_raid

ROOT = Path(__file__).resolve().parent.parent
README_PATH = ROOT / "README.md"
RESULTS_DIR = ROOT / "results"

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
CI_CELL_RE = re.compile(
    r"^\*{0,2}([+-]?\d+(?:\.\d+)?)(%?)\*{0,2}\s*\[([+-]?\d+(?:\.\d+)?)(%?),\s*([+-]?\d+(?:\.\d+)?)(%?)\]$"
)
PCT_WITH_COUNT_RE = re.compile(r"^\*{0,2}(\d+(?:\.\d+)?)%\*{0,2}\s*\((\d+)\)$")
PCT_WITH_FRAC_RE = re.compile(r"^\*{0,2}(\d+(?:\.\d+)?)%\*{0,2}\s*\((\d+)/(\d+)\)$")
PCT_WITH_FRAC_CP95_RE = re.compile(
    r"^\*{0,2}(\d+(?:\.\d+)?)%\*{0,2}\s*\((\d+)/(\d+),\s*CP95\s+(\d+(?:\.\d+)?)%\)$"
)
FRAC_RE = re.compile(r"^([\d,]+)\s*/\s*([\d,]+)$")
NUM_WITH_PARENS_RE = re.compile(r"^([\d,]+)\s*\((\d+(?:\.\d+)?)\)$")
PLAIN_NUM_RE = re.compile(r"^\*{0,2}([+-]?[\d,]+(?:\.\d+)?)(%?)\*{0,2}$")


def parse_readme_tables(markdown: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Parse every Markdown table alongside its nearest preceding heading."""
    lines = markdown.splitlines()
    heading = ""
    tables: list[tuple[str, list[str], list[list[str]]]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tables.append((heading, headers, rows))
            continue
        i += 1
    return tables


def _strip_md(cell: str) -> str:
    return cell.strip().strip("*").strip("`").strip()


def _parse_val_and_ci(cell: str) -> tuple[float, float, float]:
    m = CI_CELL_RE.match(cell.strip())
    if not m:
        raise AssertionError(f"expected value [lo, hi] cell, got {cell!r}")
    est, p1, lo, p2, hi, p3 = m.groups()
    scale = 0.01 if p1 == "%" else 1.0
    if p2 != p1 or p3 != p1:
        raise AssertionError(f"inconsistent % markers in {cell!r}")
    return float(est) * scale, float(lo) * scale, float(hi) * scale


def _parse_plain_number(cell: str) -> float:
    m = PLAIN_NUM_RE.match(cell.strip())
    if not m:
        raise AssertionError(f"expected numeric cell, got {cell!r}")
    num_s, pct = m.groups()
    val = float(num_s.replace(",", ""))
    return val * 0.01 if pct == "%" else val


def _parse_pct_with_count(cell: str) -> tuple[float, int]:
    m = PCT_WITH_COUNT_RE.match(cell.strip())
    if not m:
        raise AssertionError(f"expected 'X.XX% (N)' cell, got {cell!r}")
    return float(m.group(1)) * 0.01, int(m.group(2))


def _parse_pct_with_frac(cell: str) -> tuple[float, int, int]:
    m = PCT_WITH_FRAC_RE.match(cell.strip())
    if not m:
        raise AssertionError(f"expected 'X.XX% (k/n)' cell, got {cell!r}")
    return float(m.group(1)) * 0.01, int(m.group(2)), int(m.group(3))


def _parse_pct_with_frac_cp95(cell: str) -> tuple[float, int, int, float]:
    m = PCT_WITH_FRAC_CP95_RE.match(cell.strip())
    if not m:
        raise AssertionError(f"expected 'X.XX% (k/n, CP95 Y.YY%)' cell, got {cell!r}")
    return float(m.group(1)) * 0.01, int(m.group(2)), int(m.group(3)), float(m.group(4)) * 0.01


def _parse_frac(cell: str) -> tuple[int, int]:
    m = FRAC_RE.match(cell.strip())
    if not m:
        raise AssertionError(f"expected 'k / n' cell, got {cell!r}")
    return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))


class TestPinnedRevisions(unittest.TestCase):
    def test_all_dataset_revisions_are_pinned_40char_shas_and_recorded_in_manifests(self) -> None:
        expected_keys = {
            "liamdugan/raid",
            "qiaojin/PubMedQA",
            "gfissore/arxiv-abstracts-2021",
            "scrosseye/ELLIPSE-Corpus",
        }
        self.assertEqual(set(ep22.DATASET_REVISIONS.keys()), expected_keys)
        for name, sha in ep22.DATASET_REVISIONS.items():
            self.assertRegex(sha, SHA40_RE, msg=f"bad revision SHA for {name}: {sha!r}")

        self.assertEqual(fetch_raid.RAID_REVISION, ep22.DATASET_REVISIONS["liamdugan/raid"])
        self.assertIn(ep22.DATASET_REVISIONS["liamdugan/raid"], bcp.RAID_TRAIN_CSV_URL)
        self.assertNotIn("/main/", bcp.RAID_TRAIN_CSV_URL)
        self.assertIn(ep22.DATASET_REVISIONS["scrosseye/ELLIPSE-Corpus"], bcp.ELLIPSE_TRAIN_URL)
        self.assertNotIn("/main/", bcp.ELLIPSE_TRAIN_URL)

        manifest = json.loads((RESULTS_DIR / "calibration_pool_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("dataset_revisions"), ep22.DATASET_REVISIONS)
        self.assertEqual(manifest["licenses"]["liamdugan/raid"]["revision"], ep22.DATASET_REVISIONS["liamdugan/raid"])
        self.assertEqual(
            manifest["licenses"]["qiaojin/PubMedQA:pqa_unlabeled"]["revision"],
            ep22.DATASET_REVISIONS["qiaojin/PubMedQA"],
        )
        self.assertEqual(
            manifest["licenses"]["gfissore/arxiv-abstracts-2021"]["revision"],
            ep22.DATASET_REVISIONS["gfissore/arxiv-abstracts-2021"],
        )
        self.assertEqual(
            manifest["licenses"]["scrosseye/ELLIPSE-Corpus"]["revision"],
            ep22.DATASET_REVISIONS["scrosseye/ELLIPSE-Corpus"],
        )

        pre22 = json.loads((RESULTS_DIR / "pre2022_human_eval.json").read_text(encoding="utf-8"))
        for k in ("qiaojin/PubMedQA", "gfissore/arxiv-abstracts-2021", "liamdugan/raid"):
            self.assertEqual(pre22["dataset_revisions"][k], ep22.DATASET_REVISIONS[k])

    def test_fetch_paths_send_pinned_revision_and_guard_against_drift(self) -> None:
        # 1. eval_pre2022_human._fetch_rows rejects unpinned datasets.
        with self.assertRaises(ValueError):
            ep22._fetch_rows("unknown/unpinned-dataset", "default", "train", 0, 1)

        # 2. _fetch_rows passes revision in query string and rejects X-Revision mismatch.
        captured_urls: list[str] = []

        class _FakeResp:
            def __init__(self, x_rev: str):
                self.headers = {"X-Revision": x_rev}

            def read(self) -> bytes:
                return b'{"rows": []}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=60):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            captured_urls.append(url)
            return _FakeResp(ep22.DATASET_REVISIONS["qiaojin/PubMedQA"])

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            ep22._fetch_rows("qiaojin/PubMedQA", "pqa_labeled", "train", 0, 1)
        self.assertIn(f"revision={ep22.DATASET_REVISIONS['qiaojin/PubMedQA']}", captured_urls[-1])

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp("0" * 40)):
            with self.assertRaises(RuntimeError):
                ep22._fetch_rows("qiaojin/PubMedQA", "pqa_labeled", "train", 0, 1)

        # 3. fetch_raid.fetch includes RAID_REVISION in query string.
        raid_urls: list[str] = []

        class _FakeRaidResp:
            headers = {"X-Revision": fetch_raid.RAID_REVISION}

            def read(self) -> bytes:
                return b'{"num_rows_total": 0, "rows": []}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_raid_open(url, timeout=120):
            raid_urls.append(str(url))
            return _FakeRaidResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_raid_open):
            fetch_raid.fetch('"model"=\'human\'', 1, mock.MagicMock())
        self.assertIn(f"revision={fetch_raid.RAID_REVISION}", raid_urls[-1])

        # Verify fetch_raid fails immediately on X-Revision drift rather than masking it via retries.
        class _BadRaidResp(_FakeRaidResp):
            headers = {"X-Revision": "0" * 40}

        with mock.patch("urllib.request.urlopen", return_value=_BadRaidResp()) as open_mock:
            with self.assertRaises(RuntimeError):
                fetch_raid.fetch('"model"=\'human\'', 1, mock.MagicMock())
            self.assertEqual(open_mock.call_count, 1)

        # 4. build_calibration_pool._content_length guards Content-Length and ETag drift (case-insensitive).
        with mock.patch.object(
            bcp,
            "_http_request",
            return_value=(b"", {"content-length": "100", "Etag": '"bad"'}),
        ):
            with self.assertRaises(RuntimeError):
                bcp._content_length("https://example.com/file.csv", expected_bytes=200)
            with self.assertRaises(RuntimeError):
                bcp._content_length("https://example.com/file.csv", expected_bytes=100, expected_etag='"good"')


class TestReadmeResultsTablesParity(unittest.TestCase):
    """Parse every results table in README.md and check every number against results/*.json."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = parse_readme_tables(README_PATH.read_text(encoding="utf-8"))
        cls.by_heading: dict[str, tuple[list[str], list[list[str]]]] = {
            h: (hdr, rows) for h, hdr, rows in cls.tables
        }
        cls.ppl = json.loads((RESULTS_DIR / "baseline_ppl.json").read_text(encoding="utf-8"))
        cls.bino = json.loads((RESULTS_DIR / "baseline_binoculars.json").read_text(encoding="utf-8"))
        cls.rob = json.loads((RESULTS_DIR / "roberta.json").read_text(encoding="utf-8"))
        cls.pre22 = json.loads((RESULTS_DIR / "pre2022_human_eval.json").read_text(encoding="utf-8"))
        cls.hyg = json.loads((RESULTS_DIR / "hygiene_ablation.json").read_text(encoding="utf-8"))
        cls.zs = json.loads((RESULTS_DIR / "zeroshot_scaling.json").read_text(encoding="utf-8"))
        cls.manifest = json.loads((RESULTS_DIR / "calibration_pool_manifest.json").read_text(encoding="utf-8"))
        cls.ci = json.loads((RESULTS_DIR / "validity_bootstrap_ci.json").read_text(encoding="utf-8"))
        cls.fprobe = json.loads((RESULTS_DIR / "formatting_probe.json").read_text(encoding="utf-8"))
        cls.calib = json.loads((RESULTS_DIR / "calibration_ablations.json").read_text(encoding="utf-8"))
        cls.sel = json.loads((RESULTS_DIR / "calibration_selection.json").read_text(encoding="utf-8"))
        cls.v2 = json.loads((RESULTS_DIR / "locked_v2_eval.json").read_text(encoding="utf-8"))

    def _assert_ci_matches(self, cell: str, ref: dict, *, tol: float = 1e-4) -> None:
        est, lo, hi = _parse_val_and_ci(cell)
        key = "diff" if "diff" in ref else "estimate"
        self.assertAlmostEqual(est, ref[key], delta=tol, msg=f"estimate mismatch in {cell!r} vs {ref}")
        self.assertAlmostEqual(lo, ref["ci_low"], delta=tol, msg=f"ci_low mismatch in {cell!r} vs {ref}")
        self.assertAlmostEqual(hi, ref["ci_high"], delta=tol, msg=f"ci_high mismatch in {cell!r} vs {ref}")

    def _assert_cp95_cell_matches(self, cell: str, ref: dict, *, tol: float = 1e-4) -> None:
        rate, k, n, cp95 = _parse_pct_with_frac_cp95(cell)
        self.assertEqual(k, ref["k"])
        self.assertEqual(n, ref["n"])
        self.assertAlmostEqual(rate, ref["rate"], delta=tol)
        self.assertAlmostEqual(cp95, ref["cp_95_upper"], delta=tol)

    def test_all_readme_results_tables_are_covered(self) -> None:
        # 19 empirical results tables (3 pre-registered locked_v2, 5 in section 0) + 1 Repository layout table.
        self.assertEqual(len(self.tables), 20)
        self.assertEqual(len(self.by_heading), len(self.tables))

    def test_section1_raid_baselines_table(self) -> None:
        _, rows = self.by_heading["1. RAID baselines (2,406-row balanced sample, seed 13)"]
        self.assertEqual(len(rows), 3)
        specs = [
            (self.ppl, "ppl_lr", "paraphrase_604"),
            (self.bino, "binoculars", "paraphrase_604"),
            (self.rob, "distilroberta", "paraphrase_513"),
        ]
        lb = self.ci["legacy_raid_baselines"]["detectors"]
        for row, (raw_j, det_key, pkey) in zip(rows, specs):
            self._assert_ci_matches(row[1], lb[det_key]["clean_test"]["auroc"])
            self.assertAlmostEqual(_parse_val_and_ci(row[1])[0], raw_j["clean_auroc"], delta=1e-4)
            self._assert_ci_matches(row[2], lb[det_key]["clean_test"]["tpr_at_1pct_fpr"])
            self.assertAlmostEqual(_parse_val_and_ci(row[2])[0], raw_j["clean_tpr_at_1pct_fpr"], delta=1e-4)
            self.assertEqual(int(row[3]), raw_j["n_paraphrase"])
            self._assert_ci_matches(row[4], lb[det_key][pkey]["auroc"])
            self.assertAlmostEqual(_parse_val_and_ci(row[4])[0], raw_j["paraphrase_auroc"], delta=1e-4)
            self._assert_ci_matches(row[5], lb[det_key][pkey]["ai_recall_at_1pct_fpr"])
            self.assertAlmostEqual(_parse_val_and_ci(row[5])[0], raw_j["paraphrase_ai_recall_at_threshold"], delta=1e-4)
            self.assertAlmostEqual(_parse_plain_number(row[6]), raw_j["paraphrase_human_fpr_at_threshold"], delta=1e-4)

    def test_section2_pre2022_ood_table(self) -> None:
        _, rows = self.by_heading["2. Pre-2022 human academic OOD check and causal newline shortcut (`eval_pre2022_human.py`)"]
        self.assertEqual(len(rows), 5)
        for row, det in zip(rows[:3], ("ppl_lr", "binoculars", "distilroberta")):
            ref = self.pre22["detectors"][det]
            fpr, cnt = _parse_pct_with_count(row[1])
            self.assertAlmostEqual(fpr, ref["fpr_at_1pct_thr"], delta=1e-3)
            self.assertEqual(cnt, ref["flagged_at_1pct_thr"])
            for col_idx, dom in ((2, "pubmed_biomed"), (3, "arxiv_non_cs"), (4, "arxiv_cs")):
                dfpr, dcnt = _parse_pct_with_count(row[col_idx])
                self.assertAlmostEqual(dfpr, ref["fpr_by_domain_at_1pct_thr"][dom]["fpr"], delta=1e-3)
                self.assertEqual(dcnt, ref["fpr_by_domain_at_1pct_thr"][dom]["flagged"])

        # Row 4: 78-col wrapped DistilRoBERTa ablation (overall + per-domain).
        wfpr, wcnt = _parse_pct_with_count(rows[3][1])
        self.assertAlmostEqual(wfpr, self.pre22["distilroberta_newline_ablation"]["overall"]["wrapped78_fpr"], delta=1e-4)
        self.assertEqual(wcnt, 0)
        for col_idx, dom in ((2, "pubmed_biomed"), (3, "arxiv_non_cs"), (4, "arxiv_cs")):
            dfpr, dcnt = _parse_pct_with_count(rows[3][col_idx])
            self.assertAlmostEqual(dfpr, self.pre22["distilroberta_newline_ablation"]["by_domain"][dom]["wrapped78_fpr"], delta=1e-4)
            self.assertEqual(dcnt, 0)
        # Row 5: unanimous 3-of-3 overlap.
        ufpr, ucnt = _parse_pct_with_count(rows[4][1])
        self.assertAlmostEqual(ufpr, self.pre22["detector_overlap_at_1pct_thr"]["all_3_of_3_fpr"], delta=1e-4)
        self.assertEqual(ucnt, self.pre22["detector_overlap_at_1pct_thr"]["all_3_of_3"])

    def test_section3_hygiene_ablation_table(self) -> None:
        _, rows = self.by_heading["3. Deterministic unicode hygiene and SilverSpeak ablation (`hygiene.py`, `eval_hygiene_ablation.py`)"]
        self.assertEqual(len(rows), 12)
        cond_map = {
            "Clean raw": "clean_raw",
            "Clean with hygiene": "clean_with_hygiene",
            "Clean with hygiene*": "clean_with_hygiene",
            "10% homoglyphs (no hygiene)": "homoglyph_without_hygiene",
            "10% homoglyphs (with hygiene)": "homoglyph_with_hygiene",
            "10% homoglyphs (with hygiene)*": "homoglyph_with_hygiene",
            "10% zero-width (no hygiene)": "zero_width_without_hygiene",
            "10% zero-width (with hygiene)": "zero_width_with_hygiene",
            "10% zero-width (with hygiene)*": "zero_width_with_hygiene",
        }
        for row in rows:
            det_key = "binoculars" if "Binoculars" in row[0] else "ppl_lr"
            cond_key = cond_map[row[1]]
            ref = self.hyg["detectors"][det_key][cond_key]
            self.assertAlmostEqual(_parse_plain_number(row[2]), ref["auroc"], delta=1e-4)
            self.assertAlmostEqual(_parse_plain_number(row[3]), ref["ai_tpr_at_raid_1pct_thr"], delta=1e-4)
            self.assertAlmostEqual(_parse_plain_number(row[4]), ref["human_fpr_at_raid_1pct_thr"], delta=1e-4)
            if row[5] != "-":
                atk_key = "homoglyph" if "homoglyph" in cond_key else "zero_width"
                rec = self.hyg["attack_recovery"][atk_key]
                self.assertAlmostEqual(_parse_plain_number(row[5]), rec["exact_text_recovery_rate"], delta=1e-4)
                self.assertAlmostEqual(_parse_plain_number(row[6]), rec["integrity_notice_recall"], delta=1e-4)

    def test_section4_zeroshot_scaling_pairwise_and_per_domain_tables(self) -> None:
        # Main AD-44 scaling table with CIs.
        _, rows = self.by_heading[
            "4. Zero-shot scaling, Fast-DetectGPT, and Lastde (`zeroshot.py`, `eval_zeroshot_scaling.py`, `eval_validity_audit.py`)"
        ]
        self.assertEqual(len(rows), 12)
        ad_ci = self.ci["ad44_zeroshot_scaling"]
        for row in rows:
            sc = _strip_md(row[0])
            st = _strip_md(row[1])
            zref = self.zs["scales"][sc]["statistics"][st]
            cref = ad_ci["scales"][sc][st]
            self._assert_ci_matches(row[2], cref["clean_test"]["auroc"])
            self.assertAlmostEqual(_parse_val_and_ci(row[2])[0], zref["clean_test"]["auroc"], delta=1e-4)
            self._assert_ci_matches(row[3], cref["clean_test"]["auroc_by_model"]["gpt4"])
            self.assertAlmostEqual(_parse_val_and_ci(row[3])[0], zref["clean_test"]["auroc_by_model"]["gpt4"], delta=1e-4)
            self._assert_ci_matches(row[4], cref["clean_test"]["tpr_at_cal_1pct"])
            self.assertAlmostEqual(_parse_val_and_ci(row[4])[0], zref["clean_test"]["tpr_at_cal_1pct_thr"], delta=1e-4)
            self.assertAlmostEqual(_parse_plain_number(row[5]), zref["clean_test"]["fpr_at_cal_1pct_thr"], delta=1e-4)
            self._assert_ci_matches(row[6], cref["paraphrase_test"]["auroc"])
            self.assertAlmostEqual(_parse_val_and_ci(row[6])[0], zref["paraphrase_test"]["auroc"], delta=1e-4)
            self._assert_ci_matches(row[7], cref["paraphrase_test"]["ai_recall_at_cal_1pct"])
            self.assertAlmostEqual(_parse_val_and_ci(row[7])[0], zref["paraphrase_test"]["ai_recall_at_cal_1pct_thr"], delta=1e-4)
            ood_fpr, ood_cnt = _parse_pct_with_count(row[8])
            self.assertAlmostEqual(ood_fpr, zref["pre2022_human_ood"]["fpr_at_cal_1pct_thr"], delta=1e-4)
            self.assertEqual(ood_cnt, zref["pre2022_human_ood"]["flagged_at_cal_1pct_thr"])
            self.assertAlmostEqual(_parse_plain_number(row[9]), zref["pre2022_human_ood"]["fpr_cp_95_upper"], delta=1e-4)

        # Pairwise paired-bootstrap CI table.
        _, p_rows = self.by_heading["Pairwise paired-bootstrap 95% CIs (`results/validity_bootstrap_ci.json`)"]
        self.assertEqual(len(p_rows), 10)
        pdiffs = ad_ci["pairwise_diffs"]
        for row in p_rows:
            label = row[0]
            if label.startswith("`1.5b - 0.5b`"):
                stat = re.search(r"\(`([^`]+)`\)", label).group(1)
                ref = pdiffs["scale_1.5b_minus_0.5b"][stat]
            else:
                m = re.match(r"`([^`]+)`\s*\(`([^`]+)`\)", label)
                pair_name = m.group(1).replace(" - ", "_minus_")
                sc = m.group(2)
                ref = pdiffs["within_scale_stat_pairs"][sc][pair_name]
            self._assert_ci_matches(row[1], ref["clean_auroc"])
            self._assert_ci_matches(row[2], ref["gpt4_auroc"])
            self._assert_ci_matches(row[3], ref["clean_tpr_at_cal_1pct"])
            self._assert_ci_matches(row[4], ref["paraphrase_auroc"])
            self._assert_ci_matches(row[5], ref["paraphrase_ai_recall"])

        # Per-domain paraphrase table.
        _, d_rows = self.by_heading["Per-domain paraphrase breakdown (`results/validity_bootstrap_ci.json`)"]
        self.assertEqual(len(d_rows), 6)
        for row in d_rows:
            sc = _strip_md(row[0])
            st = _strip_md(row[1])
            bd = ad_ci["scales"][sc][st]["paraphrase_test"]["by_domain"]
            self._assert_ci_matches(row[2], bd["abstracts"]["auroc"])
            self._assert_ci_matches(row[3], bd["abstracts"]["ai_recall_at_cal_1pct"])
            self._assert_ci_matches(row[4], bd["books"]["auroc"])
            self._assert_ci_matches(row[5], bd["books"]["ai_recall_at_cal_1pct"])
            self._assert_ci_matches(row[6], bd["news"]["auroc"])
            self._assert_ci_matches(row[7], bd["news"]["ai_recall_at_cal_1pct"])

    def test_section5_calibration_pool_table(self) -> None:
        _, rows = self.by_heading["5. Expanded RAID and v1 human calibration pool (`build_calibration_pool.py`)"]
        self.assertEqual(len(rows), 3)
        strata = self.manifest["calibration_pool_strata"]
        for row in rows:
            st = _strip_md(row[0])
            ref = strata[st]
            m_cal = NUM_WITH_PARENS_RE.match(row[2])
            m_ood = NUM_WITH_PARENS_RE.match(row[3])
            self.assertIsNotNone(m_cal)
            self.assertIsNotNone(m_ood)
            self.assertEqual(int(m_cal.group(1).replace(",", "")), ref["splits"]["cal"]["n"])
            self.assertAlmostEqual(float(m_cal.group(2)), ref["splits"]["cal"]["cp95_upper_at_zero_fp"], delta=1e-5)
            self.assertEqual(int(m_ood.group(1).replace(",", "")), ref["splits"]["locked_ood_test"]["n"])
            self.assertAlmostEqual(float(m_ood.group(2)), ref["splits"]["locked_ood_test"]["cp95_upper_at_zero_fp"], delta=1e-5)
            notices = int(row[5].split("/")[0].strip())
            tot = int(row[5].split("/")[1].strip().replace(",", ""))
            self.assertEqual(notices, ref["splits"]["cal"]["hygiene_notice_count"] + ref["splits"]["locked_ood_test"]["hygiene_notice_count"])
            self.assertEqual(tot, ref["total_n"])

    def test_section6_formatting_probe_table(self) -> None:
        _, rows = self.by_heading["6. Formatting-only shortcut probe on expanded RAID (`eval_validity_audit.py`, `results/formatting_probe.json`)"]
        self.assertEqual(len(rows), 7)
        block = self.fprobe["all_train_test"]
        # Row 0: overall.
        self.assertEqual(int(re.search(r"n = (\d+)", rows[0][0]).group(1)), block["split_sizes"]["test_n"])
        self._assert_ci_matches(rows[0][1], block["raw"]["overall"])
        self._assert_ci_matches(rows[0][2], block["hygiene"]["overall"])
        self._assert_ci_matches(rows[0][3], block["hygiene_collapse_newlines"]["overall"])
        # Rows 1..6: domains.
        for row in rows[1:]:
            dom = re.search(r"`([^`]+)`", row[0]).group(1)
            n_val = int(re.search(r"n = (\d+)", row[0]).group(1))
            self.assertEqual(n_val, block["raw"]["by_domain"][dom]["n"])
            self._assert_ci_matches(row[1], block["raw"]["by_domain"][dom])
            self._assert_ci_matches(row[2], block["hygiene"]["by_domain"][dom])
            self._assert_ci_matches(row[3], block["hygiene_collapse_newlines"]["by_domain"][dom])

    def _assert_frac_matches(self, cell: str, ref: dict) -> None:
        rate, k, n = _parse_pct_with_frac(cell)
        self.assertEqual((k, n), (ref["k"], ref["n"]))
        self.assertAlmostEqual(rate, ref["rate"], delta=1e-4)

    def test_preregistered_locked_v2_tables(self) -> None:
        v2 = self.v2
        heading = next(h for h in self.by_heading if h.startswith("Pre-registered result: `locked_v2`"))
        _, rows = self.by_heading[heading]
        self.assertEqual([_strip_md(r[0]) for r in rows], ["academic_stem", "student_l2", "general"])
        for row in rows:
            s = v2["by_stratum"][_strip_md(row[0])]
            self._assert_cp95_cell_matches(row[1], s["human_fpr"])
            self.assertAlmostEqual(_parse_plain_number(row[2]), s["cp_bonferroni_3strata_upper"], delta=1e-4)
            self.assertEqual(_strip_md(row[3]), "pass" if s["pass"] else "fail")
            self.assertAlmostEqual(_parse_plain_number(row[4]), s["abstention_rate"], delta=1e-4)
        self.assertIn(f"`{v2['preregistration_sha256']}`", README_PATH.read_text(encoding="utf-8"))

        _, rows = self.by_heading["`locked_v2` human FPR by source"]
        for row in rows:
            st, col, key = (_strip_md(x) for x in row[0].split("/"))
            self._assert_cp95_cell_matches(row[1], v2["slices"][st][col][key]["human_fpr"])

        _, rows = self.by_heading["Same frozen configuration on the AI test sets (context only)"]
        c = v2["context_ai_recall"]
        self._assert_ci_matches(rows[0][1], c["raid_test_clean"]["bootstrap_95_ci"]["ai_recall_supported_150plus"])
        m = c["raid_paraphrase_test"]["domain_matched_abstracts_reviews"]
        self._assert_ci_matches(rows[1][1], m["bootstrap_95_ci"]["ai_recall_supported_150plus"])
        self._assert_frac_matches(rows[2][1], c["raid_test_non_paraphrase_attacks"]["ai_recall_supported_150plus"])
        for row in rows[3:]:
            cell = re.search(r"`(\w+)`", row[0]).group(1)
            g = c["gemini"]["by_cell"][cell]
            self.assertEqual(_parse_frac(row[1]), (g["counts"]["AI-generated"], g["n"]))

    def test_section0_selected_configuration_tables(self) -> None:
        sel = self.sel
        fl = sel["final_locked_test"]
        strata = ("academic_stem", "student_l2", "general")
        heading = next(h for h in self.by_heading if h.startswith("0. Held-out results for the selected configuration"))
        _, rows = self.by_heading[heading]
        self.assertEqual([_strip_md(r[0]) for r in rows], list(strata))
        for row in rows:
            st = _strip_md(row[0])
            s = fl["locked_ood_test_150plus_by_stratum"][st]
            self.assertEqual(_parse_frac(row[1]), (sel["splits"]["cal_fit_by_stratum"][st], sel["splits"]["select_by_stratum"][st]))
            self._assert_cp95_cell_matches(row[2], s["human_fpr"])
            self.assertAlmostEqual(_parse_plain_number(row[3]), s["cp_bonferroni_3strata_upper"], delta=1e-4)
            self.assertAlmostEqual(_parse_plain_number(row[4]), s["abstention_rate"], delta=1e-4)
        self.assertIn(sel["final_config"]["label"].replace("|", " / "), README_PATH.read_text(encoding="utf-8"))

        _, rows = self.by_heading["Selected configuration: AI recall and human flags on locked RAID tests"]
        tc, pa = fl["raid_test_clean"], fl["raid_paraphrase_test"]
        self._assert_ci_matches(rows[0][1], tc["bootstrap_95_ci"]["ai_recall_supported_150plus"])
        self._assert_cp95_cell_matches(rows[0][2], tc["human_fpr"])
        m = pa["domain_matched_abstracts_reviews"]
        self._assert_ci_matches(rows[1][1], m["bootstrap_95_ci"]["ai_recall_supported_150plus"])
        self._assert_cp95_cell_matches(rows[1][2], m["human_fpr"])
        ta = fl["raid_test_non_paraphrase_attacks"]
        self._assert_frac_matches(rows[2][1], ta["ai_recall_supported_150plus"])
        self._assert_cp95_cell_matches(rows[2][2], ta["human_fpr"])
        for row in rows[3:]:
            dom = re.search(r"`(\w+)`", row[0]).group(1)
            e = pa["per_domain"][dom]
            self._assert_frac_matches(row[1], e["ai_recall_supported_150plus"])
            if e["human_fpr"]["n"]:
                self._assert_cp95_cell_matches(row[2], e["human_fpr"])
            else:
                self.assertEqual(row[2], "-")
        self.assertEqual(len(rows), 9)

        _, rows = self.by_heading["FPR vs recall over alpha (`select` + `val_cal` only)"]
        self.assertEqual(len(rows), len(sel["alpha_sweep_select"]))
        for row, ref in zip(rows, sel["alpha_sweep_select"]):
            self.assertAlmostEqual(float(row[0]), ref["alpha"])
            self.assertAlmostEqual(float(row[1]), ref["alpha_short"])
            self.assertEqual(_parse_frac(row[2]), (ref["select_human_fpr_pooled"]["k"], ref["select_human_fpr_pooled"]["n"]))
            self.assertEqual(_parse_frac(row[3]), (ref["val_cal_human_fpr_150plus"]["k"], ref["val_cal_human_fpr_150plus"]["n"]))
            self._assert_frac_matches(row[4], ref["val_cal_ai_recall_150plus"])

        _, rows = self.by_heading["Wrong-genre matrix (locked, selected configuration)"]
        self.assertEqual(len(rows), 9)
        wg = sel["wrong_genre"]
        for row in rows:
            true_st, picked = _strip_md(row[0]), _strip_md(row[1])
            self._assert_cp95_cell_matches(row[2], wg["locked_human_150plus"][true_st][picked]["human_fpr"])
            for cell, key in ((row[3], "raid_test_clean_ai_150plus"), (row[4], "gemini_ai_generated")):
                ref = wg.get(key, {}).get(true_st, {}).get(picked)
                if ref is None:
                    self.assertEqual(cell, "-")
                else:
                    self._assert_frac_matches(cell, ref["ai_recall_supported_150plus"])

        heading = next(h for h in self.by_heading if h.startswith("Gemini test set"))
        _, rows = self.by_heading[heading]
        g = sel["gemini_eval"]
        for row in rows[:-1]:
            e = g["by_cell"][_strip_md(row[0])]
            self._assert_frac_matches(row[2], e["ai_recall_all"])
            self.assertAlmostEqual(_parse_plain_number(row[3]), e["ai_abstention_rate"], delta=1e-4)
        self._assert_frac_matches(rows[-1][2], g["source_humans_unpolished_flag_rate"])

    def test_section7_calibration_and_ablation_tables(self) -> None:
        # Table 7a: Ablation 1 (conformal granularity).
        _, g_rows = self.by_heading[
            "7. Conformal calibration, cross-family agreement, and OOD/length ablations (`calibrate.py`, `eval_calibration.py`, `results/calibration_ablations.json`)"
        ]
        self.assertEqual(len(g_rows), 3)
        ab1 = self.calib["ablation_1_conformal_granularity"]
        for row in g_rows:
            mode = _strip_md(row[0])
            entry = ab1[mode]
            ood = entry["locked_ood_test_150plus_by_stratum"]
            self._assert_cp95_cell_matches(row[1], ood["academic_stem"]["human_fpr"])
            self._assert_cp95_cell_matches(row[2], ood["student_l2"]["human_fpr"])
            self._assert_cp95_cell_matches(row[3], ood["general"]["human_fpr"])
            self._assert_ci_matches(row[4], entry["raid_test_clean"]["bootstrap_95_ci"]["ai_recall_supported_150plus"])
            r150, k150, n150 = _parse_pct_with_frac(row[5])
            ref150 = entry["raid_test_clean_by_length_bin"]["150_299"]["ai_recall_all"]
            self.assertEqual((k150, n150), (ref150["k"], ref150["n"]))
            self.assertAlmostEqual(r150, ref150["rate"], delta=1e-4)
            r300, k300, n300 = _parse_pct_with_frac(row[6])
            ref300 = entry["raid_test_clean_by_length_bin"]["300_plus"]["ai_recall_all"]
            self.assertEqual((k300, n300), (ref300["k"], ref300["n"]))
            self.assertAlmostEqual(r300, ref300["rate"], delta=1e-4)
            self._assert_ci_matches(
                row[7],
                entry["raid_paraphrase_test"]["domain_matched_abstracts_reviews"]["bootstrap_95_ci"]["ai_recall_supported_150plus"],
            )

        # Table 7b: Ablation 2 (combination rules & zero-shot families).
        _, c_rows = self.by_heading[
            "Combination rules and zero-shot families (`stratum_covariate`, `results/calibration_ablations.json`)"
        ]
        self.assertEqual(len(c_rows), 8)
        ab2 = self.calib["ablation_2_combination_and_families"]
        for row in c_rows:
            strat = _strip_md(row[0])
            entry = ab2[strat]
            ood = entry["locked_ood_test_150plus_by_stratum"]
            expected_ship = "PASS" if all(v["passes_1pct_cp95_ship_gate"] for v in ood.values()) else "FAIL"
            self.assertEqual(_strip_md(row[1]), expected_ship)
            self._assert_cp95_cell_matches(row[2], ood["academic_stem"]["human_fpr"])
            self._assert_cp95_cell_matches(row[3], ood["student_l2"]["human_fpr"])
            self._assert_cp95_cell_matches(row[4], ood["general"]["human_fpr"])
            self._assert_ci_matches(row[5], entry["raid_test_clean"]["bootstrap_95_ci"]["ai_recall_supported_150plus"])
            self._assert_ci_matches(
                row[6],
                entry["raid_paraphrase_test"]["domain_matched_abstracts_reviews"]["bootstrap_95_ci"]["ai_recall_supported_150plus"],
            )

        # Table 7c: Ablation 4 (pretrained vs fine-tuned OOD embeddings).
        _, o_rows = self.by_heading[
            "Partial-Mahalanobis OOD gate: frozen pretrained vs fine-tuned embeddings (`results/calibration_ablations.json`)"
        ]
        self.assertEqual(len(o_rows), 4)
        ab4 = self.calib["ablation_4_ood_gate"]
        mc = ab4["mahalanobis_comparison"]
        row_specs = [
            ("with_ood_gate_pretrained_partial_drop5", "pretrained_partial_drop5"),
            ("with_ood_gate_pretrained_full_drop0", "pretrained_full_drop0"),
            ("with_ood_gate_finetuned_partial_drop5", "finetuned_partial_drop5"),
            ("no_ood_gate", None),
        ]
        for row, (ab_key, mc_key) in zip(o_rows, row_specs):
            entry = ab4[ab_key]
            ood_k, ood_n = _parse_frac(row[1])
            self.assertEqual(ood_k, entry["locked_ood_test_150plus_overall"]["ood_flagged_count"])
            self.assertEqual(ood_n, entry["locked_ood_test_150plus_overall"]["n"])
            if mc_key is not None:
                cls_rates = mc[mc_key]["raid_test_clean_150plus_ood_flag_rate_by_class"]
                hr, hk, hn = _parse_pct_with_frac(row[2])
                self.assertEqual((hk, hn), (cls_rates["human_150plus"]["k"], cls_rates["human_150plus"]["n"]))
                self.assertAlmostEqual(hr, cls_rates["human_150plus"]["rate"], delta=1e-4)
                ar, ak, an = _parse_pct_with_frac(row[3])
                self.assertEqual((ak, an), (cls_rates["ai_150plus"]["k"], cls_rates["ai_150plus"]["n"]))
                self.assertAlmostEqual(ar, cls_rates["ai_150plus"]["rate"], delta=1e-4)
            else:
                self.assertEqual(row[2], "-")
                self.assertEqual(row[3], "-")
            self._assert_ci_matches(row[4], entry["raid_test_clean"]["bootstrap_95_ci"]["ai_recall_supported_150plus"])
            fp_k, fp_n = _parse_frac(row[5])
            self.assertEqual((fp_k, fp_n), (entry["raid_test_clean"]["human_fpr"]["k"], entry["raid_test_clean"]["human_fpr"]["n"]))


if __name__ == "__main__":
    unittest.main()
