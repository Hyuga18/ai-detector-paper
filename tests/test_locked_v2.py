"""Offline tests for build_locked_v2.py filtering and passage-extraction logic."""
import unittest

import build_locked_v2 as bl2


def _words(n: int, word: str = "river") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


class TestPassageExtraction(unittest.TestCase):
    def test_pg19_passage_starts_mid_book_skips_headings_and_respects_bounds(self) -> None:
        paras = [f"Chapter {i}" if i % 5 == 0 else (_words(60, f"w{i}x") + ".") for i in range(40)]
        text = "\n\n".join(p.replace(" ", "\n", 3) for p in paras)  # hard-wrapped like Gutenberg
        out = bl2.extract_pg19_passage(text)
        self.assertIsNotNone(out)
        n = len(out.split())
        self.assertGreaterEqual(n, bl2.MIN_WORDS)
        self.assertLessEqual(n, bl2.MAX_WORDS)
        self.assertNotIn("Chapter", out)
        self.assertNotIn("\n", out.strip().replace("\n\n", ""))
        self.assertIn("w21x", out)  # taken from the middle (para 20 is a heading), not the front matter
        self.assertIsNone(bl2.extract_pg19_passage("Short book.\n\nThe end."))

    def test_wiki_lead_stops_at_first_heading(self) -> None:
        lead = _words(90, "a") + ".\n\n" + _words(80, "b") + "."
        text = lead + "\n\nHistory\n\n" + _words(200, "c") + "."
        out = bl2.extract_wiki_lead(text)
        self.assertIn("b79", out)
        self.assertNotIn("c0", out)
        self.assertIsNone(bl2.extract_wiki_lead(_words(60) + ".\n\nHistory\n\n" + _words(300, "c") + "."))

    def test_news_dateline_strip_and_sentence_truncation(self) -> None:
        art = "LONDON, England (CNN) -- " + " ".join(f"Sentence number {i} is here." for i in range(200))
        out = bl2.clean_news_article(art)
        self.assertTrue(out.startswith("Sentence number 0"))
        self.assertLessEqual(len(out.split()), bl2.MAX_WORDS)
        self.assertTrue(out.endswith("."))


class TestFilteringAndBalance(unittest.TestCase):
    def test_filter_drops_known_ids_short_docs_and_near_duplicates(self) -> None:
        ref_text = _words(200, "ref")
        rows = [
            {"id": "known", "clean_text": _words(200, "k"), "word_count": 200},
            {"id": "short", "clean_text": _words(100, "s"), "word_count": 100},
            {"id": "dup_of_ref", "clean_text": ref_text + " extra", "word_count": 201},
            {"id": "ok1", "clean_text": _words(180, "o"), "word_count": 180},
            {"id": "dup_of_ok1", "clean_text": _words(180, "o"), "word_count": 180},
        ]
        kept, stats = bl2.filter_candidates(rows, ref_ids={"known"}, ref_texts=[ref_text])
        self.assertEqual([r["id"] for r in kept], ["ok1"])
        self.assertEqual(stats, {"in": 5, "known_id": 1, "under_min_words": 1, "near_dup_reference": 1, "near_dup_internal": 1, "kept": 1})

    def test_balanced_take_caps_each_cell_deterministically(self) -> None:
        rows = [{"id": f"{c}{i}", "cell": c} for c in "abc" for i in range(10)]
        rows += [{"id": "a_dup_group", "cell": "a"}]
        out = bl2.balanced_take(rows, key=lambda r: r["cell"], cap=4, seed=13)
        self.assertEqual(sorted(r["cell"] for r in out), ["a"] * 4 + ["b"] * 4 + ["c"] * 4)
        self.assertEqual(out, bl2.balanced_take(rows, key=lambda r: r["cell"], cap=4, seed=13))
        few = bl2.balanced_take(rows[:2], key=lambda r: r["cell"], cap=4, seed=13)
        self.assertEqual(len(few), 2)


if __name__ == "__main__":
    unittest.main()
