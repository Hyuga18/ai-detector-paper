"""Deterministic obfuscation and bypasser hygiene preprocessing (AD-37).

Step 0 of the detection pipeline (strictly defensive; no attack generators here):
  1. Strip and count invisible zero-width, soft-hyphen, bidi control, Unicode Tag
     (U+E0000-U+E007F), and blank filler characters.
  2. Apply Unicode NFKC normalization (counting fullwidth Latin/digits plus multi-char
     token Math Alphanumeric, Letterlike Math, and Roman-numeral lookalikes, while
     folding ordinary PDF ligatures like ﬁ/ﬂ and standalone STEM math variables without
     raising false integrity alerts).
  3. Map TR39 Cyrillic and Greek Latin-homoglyphs inside mixed-script tokens and
     all-homoglyph tokens in Latin-dominant documents (preserving genuine Cyrillic words
     and standalone lowercase Greek STEM variables).
  4. Normalize horizontal whitespace and unwrap hard single-line breaks.
  5. Emit a separate integrity notice when >= 3 anomalous characters are found (or >= 1
     explicit bidi override/isolate Trojan-Source control); this notice is never turned
     directly into an AI verdict.
"""
from dataclasses import dataclass
import re
import unicodedata

INTEGRITY_NOTICE_THRESHOLD = 3
INTEGRITY_NOTICE_MESSAGE = "Hidden or substituted characters found"

BIDI_OVERRIDE_CHARS = frozenset(
    {
        "\u202a",  # LRE
        "\u202b",  # RLE
        "\u202c",  # PDF
        "\u202d",  # LRO
        "\u202e",  # RLO
        "\u2066",  # LRI
        "\u2067",  # RLI
        "\u2068",  # FSI
        "\u2069",  # PDI
    }
)

INVISIBLE_CHARS = frozenset(
    {
        "\u00ad",  # SOFT HYPHEN
        "\u034f",  # COMBINING GRAPHEME JOINER
        "\u061c",  # ARABIC LETTER MARK
        "\u115f",  # HANGUL CHOSEONG FILLER
        "\u1160",  # HANGUL JUNGSEONG FILLER
        "\u180e",  # MONGOLIAN VOWEL SEPARATOR
        "\u200b",  # ZERO WIDTH SPACE
        "\u200c",  # ZERO WIDTH NON-JOINER
        "\u200d",  # ZERO WIDTH JOINER
        "\u200e",  # LEFT-TO-RIGHT MARK
        "\u200f",  # RIGHT-TO-LEFT MARK
        "\u2060",  # WORD JOINER
        "\u2061",  # FUNCTION APPLICATION
        "\u2062",  # INVISIBLE TIMES
        "\u2063",  # INVISIBLE SEPARATOR
        "\u2064",  # INVISIBLE PLUS
        "\u2800",  # BRAILLE PATTERN BLANK
        "\u3164",  # HANGUL FILLER
        "\ufeff",  # ZERO WIDTH NO-BREAK SPACE / BOM
        "\uffa0",  # HALFWIDTH HANGUL FILLER
    }
) | BIDI_OVERRIDE_CHARS

# Unicode TR39 single-character Cyrillic & Greek visual homoglyphs of ASCII Latin letters.
CONFUSABLE_TO_LATIN: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0441": "c",  # с
    "\u0501": "d",  # ԁ
    "\u0435": "e",  # е
    "\u04bb": "h",  # һ
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u051b": "q",  # ԛ
    "\u0455": "s",  # ѕ
    "\u051d": "w",  # ԝ
    "\u0445": "x",  # х
    "\u0443": "y",  # у
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0421": "C",  # С
    "\u0415": "E",  # Е
    "\u050c": "G",  # Ԍ
    "\u041d": "H",  # Н
    "\u0406": "I",  # І
    "\u0408": "J",  # Ј
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0405": "S",  # Ѕ
    "\u0422": "T",  # Т
    "\u051c": "W",  # Ԝ
    "\u0425": "X",  # Х
    "\u04ae": "Y",  # Ү
    # Greek uppercase
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
    # Greek lowercase visual lookalikes (only mapped inside mixed-script or multi-char tokens)
    "\u03bf": "o",  # ο
    "\u03b9": "i",  # ι
    "\u03bd": "v",  # ν
    "\u03c1": "p",  # ρ
    "\u03ba": "k",  # κ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
}

# Lowercase Greek symbols commonly used standalone as variables in STEM prose (e.g. ρ = 0.9, ν = 3).
STANDALONE_GREEK_LOWER = frozenset(ch for ch in CONFUSABLE_TO_LATIN if 0x03B1 <= ord(ch) <= 0x03C9)

ALPHA_RUN_RE = re.compile(r"[^\W\d_]+")
TOKEN_RUN_RE = re.compile(r"\w+")
WHITESPACE_RE = re.compile(r"\s+")
PARA_SPLIT_RE = re.compile(r"\n[ \t]*\n+")


@dataclass(frozen=True)
class HygieneReport:
    cleaned_text: str
    invisible_count: int
    confusable_count: int
    nfkc_lookalike_count: int
    total_anomalies: int
    integrity_notice: bool
    integrity_message: str | None
    sample_codepoints: tuple[str, ...] = ()


def _is_invisible_char(ch: str) -> bool:
    if ch in INVISIBLE_CHARS:
        return True
    o = ord(ch)
    return (0xE0000 <= o <= 0xE007F) or (0x206A <= o <= 0x206F) or (0xFFF9 <= o <= 0xFFFB)


def _is_latin_letter(ch: str) -> bool:
    o = ord(ch)
    if (65 <= o <= 90) or (97 <= o <= 122):
        return True
    if o < 128 or not ch.isalpha():
        return False
    return "LATIN" in unicodedata.name(ch, "")


def _is_fullwidth_alnum(ch: str) -> bool:
    o = ord(ch)
    return (0xFF10 <= o <= 0xFF19) or (0xFF21 <= o <= 0xFF3A) or (0xFF41 <= o <= 0xFF5A)


def _is_contextual_nfkc_lookalike(ch: str) -> bool:
    """Math Alphanumeric, Letterlike Math holes, or Roman numeral lookalikes folding to ASCII."""
    o = ord(ch)
    if (0x1D400 <= o <= 0x1D7FF) or (0x2100 <= o <= 0x214F) or (0x2160 <= o <= 0x217F):
        norm = unicodedata.normalize("NFKC", ch)
        return bool(norm) and norm.isascii() and norm.isalnum()
    return False


def _record_codepoint(samples: list[str], seen: set[str], ch: str, limit: int = 8) -> None:
    if len(samples) >= limit:
        return
    tag = f"U+{ord(ch):04X}"
    if tag not in seen:
        seen.add(tag)
        samples.append(tag)


def clean_hygiene(text: str | None, *, collapse_newlines: bool = False) -> HygieneReport:
    """Clean obfuscation artifacts and report hidden/substituted character counts."""
    if not isinstance(text, str) or not text:
        return HygieneReport("", 0, 0, 0, 0, False, None, ())

    samples: list[str] = []
    seen_cp: set[str] = set()

    # 1. Strip invisible zero-width, soft-hyphen, bidi, Unicode Tag, and blank filler characters.
    invisible_count = 0
    bidi_override_count = 0
    kept_chars: list[str] = []
    for ch in text:
        if _is_invisible_char(ch):
            invisible_count += 1
            if ch in BIDI_OVERRIDE_CHARS:
                bidi_override_count += 1
            _record_codepoint(samples, seen_cp, ch)
        else:
            kept_chars.append(ch)
    step1 = "".join(kept_chars)

    # 2. Count NFKC lookalikes before normalization: always count fullwidth alphanumerics,
    # and count Math/Letterlike/Roman lookalikes inside words mixed with ordinary Latin,
    # words of length >= 3, or all-lowercase 2+ letter tokens (preserving standalone STEM
    # variables like x, y, ℝⁿ, 𝐀𝐱 and ordinary PDF ligatures like ﬁ/ﬂ).
    nfkc_lookalike_count = 0
    for match in TOKEN_RUN_RE.finditer(step1):
        tok = match.group(0)
        lookalikes = [ch for ch in tok if _is_contextual_nfkc_lookalike(ch)]
        has_regular_latin = any(_is_latin_letter(ch) and unicodedata.category(ch) != "Lm" for ch in tok)
        is_obfuscated_word = bool(lookalikes) and (
            has_regular_latin
            or len(lookalikes) >= 3
            or (len(lookalikes) >= 2 and all(unicodedata.normalize("NFKC", ch).islower() for ch in lookalikes))
        )
        for ch in tok:
            if _is_fullwidth_alnum(ch) or (is_obfuscated_word and _is_contextual_nfkc_lookalike(ch)):
                nfkc_lookalike_count += 1
                _record_codepoint(samples, seen_cp, ch)
    step2 = unicodedata.normalize("NFKC", step1)

    # 3. Map TR39 Cyrillic & Greek confusables in mixed-script or all-homoglyph Latin-doc tokens.
    alpha_count = 0
    latin_doc_count = 0
    confusable_doc_count = 0
    for ch in step2:
        if ch.isalpha():
            alpha_count += 1
            if _is_latin_letter(ch):
                latin_doc_count += 1
            elif ch in CONFUSABLE_TO_LATIN:
                confusable_doc_count += 1

    confusable_count = 0
    if confusable_doc_count == 0:
        step3 = step2
    else:
        is_latin_dominant_doc = (
            alpha_count > 0
            and latin_doc_count > 0
            and ((latin_doc_count + confusable_doc_count) / alpha_count) >= 0.70
        )

        def _replace_run(match: re.Match[str]) -> str:
            nonlocal confusable_count
            tok = match.group(0)
            if not any(ch in CONFUSABLE_TO_LATIN for ch in tok):
                return tok
            has_latin = any(_is_latin_letter(ch) for ch in tok)
            all_confusable = all(ch in CONFUSABLE_TO_LATIN for ch in tok)

            should_map = has_latin or (
                is_latin_dominant_doc
                and all_confusable
                and not (len(tok) == 1 and tok in STANDALONE_GREEK_LOWER)
            )
            if not should_map:
                return tok

            out: list[str] = []
            for ch in tok:
                mapped = CONFUSABLE_TO_LATIN.get(ch)
                if mapped is not None:
                    confusable_count += 1
                    _record_codepoint(samples, seen_cp, ch)
                    out.append(mapped)
                else:
                    out.append(ch)
            return "".join(out)

        step3 = ALPHA_RUN_RE.sub(_replace_run, step2)

    # 4. Normalize line endings and horizontal whitespace (unwrapping single hard line breaks).
    step4 = step3.replace("\r\n", "\n").replace("\r", "\n")
    if collapse_newlines:
        cleaned = WHITESPACE_RE.sub(" ", step4).strip()
    else:
        paragraphs = []
        for para in PARA_SPLIT_RE.split(step4):
            unwrapped = WHITESPACE_RE.sub(" ", para).strip()
            if unwrapped:
                paragraphs.append(unwrapped)
        cleaned = "\n\n".join(paragraphs)

    total = invisible_count + confusable_count + nfkc_lookalike_count
    notice = total >= INTEGRITY_NOTICE_THRESHOLD or bidi_override_count >= 1
    return HygieneReport(
        cleaned_text=cleaned,
        invisible_count=invisible_count,
        confusable_count=confusable_count,
        nfkc_lookalike_count=nfkc_lookalike_count,
        total_anomalies=total,
        integrity_notice=notice,
        integrity_message=INTEGRITY_NOTICE_MESSAGE if notice else None,
        sample_codepoints=tuple(samples),
    )
