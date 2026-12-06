"""Focused tests for deterministic unicode/homoglyph hygiene and ablation helpers (AD-37)."""
import unittest

import numpy as np

import eval_hygiene_ablation as ab
import hygiene


class TestHygiene(unittest.TestCase):
    def test_clean_english_text_and_empty_inputs(self):
        text = "This study examines seasonal rainfall patterns across coastal stations.\n\nResults held in 2021."
        rep = hygiene.clean_hygiene(text)
        self.assertEqual(rep.cleaned_text, text)
        self.assertEqual(rep.total_anomalies, 0)
        self.assertFalse(rep.integrity_notice)
        self.assertIsNone(rep.integrity_message)
        self.assertEqual(rep.sample_codepoints, ())

        for empty in [None, "", "   \n\t  "]:
            rep_e = hygiene.clean_hygiene(empty)
            self.assertEqual(rep_e.cleaned_text, "")
            self.assertEqual(rep_e.total_anomalies, 0)
            self.assertFalse(rep_e.integrity_notice)

    def test_strips_invisible_zero_width_soft_hyphen_unicode_tags_and_fillers(self):
        attacked = "This\u200b study\u200c exam\u00adines\u2060 rain\U000e0020fall\U000e0061\u3164\u2800."
        rep = hygiene.clean_hygiene(attacked)
        self.assertEqual(rep.cleaned_text, "This study examines rainfall.")
        self.assertEqual(rep.invisible_count, 8)
        self.assertEqual(rep.total_anomalies, 8)
        self.assertTrue(rep.integrity_notice)
        self.assertEqual(rep.integrity_message, "Hidden or substituted characters found")

    def test_strips_bidi_overrides_and_raises_notice_even_at_count_two(self):
        # Trojan-Source-style RLO/PDF pair (only 2 chars) must strip AND trigger integrity notice.
        trojan = "This paper \u202esecret\u202c uses \u2066isolates\u2069 and \u200emarks\u200f."
        rep = hygiene.clean_hygiene(trojan)
        self.assertEqual(rep.cleaned_text, "This paper secret uses isolates and marks.")
        self.assertEqual(rep.invisible_count, 6)
        self.assertTrue(rep.integrity_notice)

        minimal_bidi = "Safe \u202ereversed\u202c text."
        rep_min = hygiene.clean_hygiene(minimal_bidi)
        self.assertEqual(rep_min.cleaned_text, "Safe reversed text.")
        self.assertEqual(rep_min.invisible_count, 2)
        self.assertTrue(rep_min.integrity_notice)

    def test_integrity_notice_threshold_is_three_for_non_bidi_anomalies(self):
        rep2 = hygiene.clean_hygiene("This\u200b study\u00ad works.")
        self.assertEqual(rep2.total_anomalies, 2)
        self.assertFalse(rep2.integrity_notice)
        self.assertIsNone(rep2.integrity_message)

        rep3 = hygiene.clean_hygiene("This\u200b study\u00ad works\u2060.")
        self.assertEqual(rep3.total_anomalies, 3)
        self.assertTrue(rep3.integrity_notice)

    def test_maps_cyrillic_greek_and_standalone_uppercase_greek_homoglyphs(self):
        # Mixed-script ("thе", "prоblem"), all-Cyrillic English words ("а", "саѕе"),
        # Greek uppercase omicron ("Οne"), and standalone uppercase Greek "Ο", "Α", "Ι".
        attacked = "\u039fne \u0441\u0430\u0455\u0435 in \u0430 th\u0435 pr\u043eblem runs in \u039f(n log n) by Dr. \u039f'Brien and \u0399."
        rep = hygiene.clean_hygiene(attacked)
        self.assertEqual(rep.cleaned_text, "One case in a the problem runs in O(n log n) by Dr. O'Brien and I.")
        self.assertEqual(rep.confusable_count, 11)
        self.assertTrue(rep.integrity_notice)

    def test_maps_mixed_accented_latin_and_cyrillic_tokens(self):
        attacked = "Caf\u00e9 \u0430nd na\u00efv\u0435 r\u00e9sum\u0435."
        rep = hygiene.clean_hygiene(attacked)
        self.assertEqual(rep.cleaned_text, "Café and naïve résume.")
        self.assertEqual(rep.confusable_count, 3)
        self.assertTrue(rep.integrity_notice)

    def test_preserves_legitimate_greek_math_russian_and_non_latin_docs_with_acronym(self):
        text = "We set α = 0.05, β = 0.2, ρ = 0.9, ν = 3, and compare data from Москва and Киев in English prose."
        rep = hygiene.clean_hygiene(text)
        self.assertEqual(rep.cleaned_text, text)
        self.assertEqual(rep.confusable_count, 0)
        self.assertFalse(rep.integrity_notice)

        # Pure Cyrillic prose containing a single English acronym ("AI") must stay untouched.
        russian = "Исследование алгоритмов машинного обучения и систем AI в университете."
        rep_ru = hygiene.clean_hygiene(russian)
        self.assertEqual(rep_ru.cleaned_text, russian)
        self.assertEqual(rep_ru.confusable_count, 0)
        self.assertFalse(rep_ru.integrity_notice)

    def test_nfkc_lookalikes_flag_obfuscation_without_false_alerts_on_stem_or_ligatures(self):
        # Fullwidth + multi-char math words + Letterlike Math holes + Roman numerals inside words.
        attacked = "This \uff53\uff54\uff55\uff44\uff59 uses \U0001d41a\U0001d422 \u210d\u212f\u2113\u2113\u2134 and Th\u2170s mo\u217ee\u217c."
        rep = hygiene.clean_hygiene(attacked)
        self.assertEqual(rep.cleaned_text, "This study uses ai Hello and This model.")
        self.assertEqual(rep.nfkc_lookalike_count, 15)
        self.assertTrue(rep.integrity_notice)

        # Standalone Unicode STEM math variables (1-char x, y, R, b; 2-char Ax = 2 < 3) must not false-alert.
        stem = "Let \U0001d431, \U0001d432 \u2208 \u211d\u207f satisfy \U0001d400\U0001d431 = \U0001d41b for any matrix."
        rep_stem = hygiene.clean_hygiene(stem)
        self.assertFalse(rep_stem.integrity_notice)

        # Standard PDF typographic ligatures fold cleanly without false alerts.
        pdf = "The \ufb01rst \ufb02ow \ufb01eld \ufb02ux measurement was recorded cleanly."
        rep_pdf = hygiene.clean_hygiene(pdf)
        self.assertEqual(rep_pdf.cleaned_text, "The first flow field flux measurement was recorded cleanly.")
        self.assertEqual(rep_pdf.nfkc_lookalike_count, 0)
        self.assertFalse(rep_pdf.integrity_notice)

    def test_sample_codepoints_are_deduplicated_immutable_and_capped_at_eight(self):
        chars = "\u200b\u200b\u200c\u200d\u2060\u00ad\u034f\u200e\u200f\ufeff\u2800"
        rep = hygiene.clean_hygiene("Word" + chars + "end.")
        self.assertIsInstance(rep.sample_codepoints, tuple)
        self.assertEqual(len(rep.sample_codepoints), 8)
        self.assertEqual(len(set(rep.sample_codepoints)), 8)

    def test_whitespace_and_newline_normalization_modes(self):
        raw = "First line\nof one paragraph.\r\n\r\nSecond\u00a0paragraph\twith   spaces."
        para_mode = hygiene.clean_hygiene(raw, collapse_newlines=False)
        self.assertEqual(para_mode.cleaned_text, "First line of one paragraph.\n\nSecond paragraph with spaces.")

        flat_mode = hygiene.clean_hygiene(raw, collapse_newlines=True)
        self.assertEqual(flat_mode.cleaned_text, "First line of one paragraph. Second paragraph with spaces.")

    def test_silverspeak_homoglyph_and_zero_width_roundtrips_including_standalone_o(self):
        original = "Dr. O'Brien proved this runs in O(n log n) across multiple scientific domains."
        attacked, n_sub = ab.inject_homoglyphs(original, rate=1.0, seed=13)
        self.assertGreater(n_sub, 10)
        rep = hygiene.clean_hygiene(attacked)
        self.assertEqual(rep.cleaned_text, original)
        self.assertEqual(rep.confusable_count, n_sub)
        self.assertTrue(rep.integrity_notice)

        zw, n_ins = ab.inject_zero_width(original, rate=0.5, seed=13)
        self.assertGreater(n_ins, 3)
        rep_zw = hygiene.clean_hygiene(zw)
        self.assertEqual(rep_zw.cleaned_text, original)
        self.assertEqual(rep_zw.invisible_count, n_ins)
        self.assertTrue(rep_zw.integrity_notice)

        with self.assertRaises(ValueError):
            ab.inject_homoglyphs(original, rate=1.5)
        with self.assertRaises(ValueError):
            ab.inject_zero_width(original, rate=-0.1)

    def test_ablation_helpers_and_metrics(self):
        clean_docs = [
            "This study analyzes ocean temperatures across coastal buoys from 2010 to 2020.",
            "Second document with ordinary prose and standard punctuation across multiple sentences.",
        ]
        alerts = ab.summarize_clean_human_alerts(clean_docs, clean_docs)
        self.assertEqual(alerts["pre2022_academic"]["integrity_notice_count"], 0)
        self.assertEqual(alerts["raid_clean_human"]["integrity_notice_rate"], 0.0)

        sets = ab.build_attacked_sets(clean_docs, rate=0.35, seed=13)
        self.assertEqual(sets["homoglyph"]["rate"], 0.35)
        self.assertEqual(sets["homoglyph"]["exact_text_recovery_rate"], 1.0)
        self.assertEqual(sets["zero_width"]["exact_text_recovery_rate"], 1.0)
        self.assertEqual(sets["homoglyph"]["integrity_notice_recall"], 1.0)
        self.assertEqual(sets["zero_width"]["integrity_notice_recall"], 1.0)

        m = ab._metrics(np.array([0.1, 0.2, 0.8]), np.array([0.7, 0.9, 0.95]), thr=0.75)
        self.assertAlmostEqual(m["ai_tpr_at_raid_1pct_thr"], round(2 / 3, 4))
        self.assertAlmostEqual(m["human_fpr_at_raid_1pct_thr"], round(1 / 3, 4))
        self.assertGreater(m["auroc"], 0.8)


if __name__ == "__main__":
    unittest.main()
