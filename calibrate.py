"""Post-hoc calibration, Mondrian conformal p-values, OOD/length gates, and verdict layer (AD-16).

Implements Steps 1-3 of the frozen AD-16 calibration spec (`docs/ad16_calibration_spec.md`):
  1. Pre-scoring gates on Step 0 hygiene-cleaned text: deterministic English-prose support check
     (rejecting non-English or mostly code/math/tables/references), < 150 word `Insufficient text`
     gate, 150-299 word strict `alpha_short = 0.002` gate, and per-stratum partial-Mahalanobis OOD
     abstention (Kuznetsov et al., Findings of EMNLP 2024) fit on `>= 150`-word calibration docs.
  2. Post-hoc temperature scaling (Guo et al., ICML 2017) fit strictly on validation logits.
  3. Three-stratum Mondrian split-conformal p-values (Zhu et al., ACL 2025) calibrated strictly on
     `>= 150`-word human documents (`academic_stem`, `student_l2`, `general`), with per-stratum
     `log(word_count)` location-scale covariate standardization (Option 2A) and raw/global modes
     for AD-39 ablations: `p_f = (1 + #{cal >= r_f}) / (n + 1)`.
  4. Four-output cross-family verdict rules (`AI-generated`, `AI-edited / paraphrased`,
     `No strong AI signal`, `Inconclusive`), keeping Step 0 hygiene notices separate and never
     using post-2022 AI-cliche word lists.
"""
from dataclasses import dataclass
import math
import re
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import theilslopes
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import GroupKFold, KFold

import hygiene

STRATA = ("academic_stem", "student_l2", "general")
LENGTH_BINS = ("under_150", "150_299", "300_plus")
CONFORMAL_MODES = ("stratum_covariate", "stratum_raw", "global_covariate", "global_raw")
ConformalMode = Literal["stratum_covariate", "stratum_raw", "global_covariate", "global_raw"]

VERDICT_AI_GENERATED = "AI-generated"
VERDICT_AI_EDITED = "AI-edited / paraphrased"
VERDICT_NO_STRONG_SIGNAL = "No strong AI signal"
VERDICT_INCONCLUSIVE = "Inconclusive"
VERDICT_INSUFFICIENT_TEXT = "Insufficient text"
VERDICT_NOT_SUPPORTED = "Not supported"
VERDICT_INCONCLUSIVE_OOD = "Inconclusive (unfamiliar genre)"

MIN_WORDS_SUPPORTED = 150
LONG_TEXT_WORDS = 300

ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "about", "after", "against", "all", "also", "although", "an", "and",
        "another", "any", "are", "at", "be", "became", "because", "become",
        "been", "before", "being", "between", "both", "but", "by", "can",
        "could", "did", "does", "during", "each", "even", "every", "first",
        "for", "from", "had", "has", "have", "having", "he", "her", "here",
        "him", "his", "how", "however", "if", "in", "including", "into", "is",
        "it", "its", "just", "known", "like", "made", "make", "many", "may",
        "might", "more", "most", "much", "must", "my", "not", "of", "on",
        "one", "only", "or", "other", "our", "out", "over", "own", "said",
        "same", "she", "should", "since", "some", "still", "such", "than",
        "that", "the", "their", "them", "then", "there", "therefore", "these",
        "they", "this", "those", "though", "through", "to", "two", "under",
        "until", "up", "used", "using", "very", "was", "we", "well", "were",
        "what", "when", "where", "whether", "which", "while", "who", "will",
        "with", "within", "without", "would", "you", "your",
    }
)

ALPHA_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CODE_SYNTAX_RE = re.compile(
    r"(?:\bdef\s+[A-Za-z_]\w*\s*\(|\bclass\s+[A-Za-z_]\w*\s*[\(\{:]"
    r"|\bfunction\s+[A-Za-z_]\w*\s*\(|\b(?:const|let|var)\s+[A-Za-z_]\w*\s*[:=]"
    r"|\bfrom\s+[A-Za-z_][\w.]*\s+import\s+|\bimport\s+(?:\{|[A-Za-z_][\w.]*(?:\s+as\b|\s*;|\s*$))"
    r"|\breturn\s+[^.\n]{1,60}[;\)\}]|^\s*return\b|#include\s*[<\"']"
    r"|\bpublic\s+(?:static|class|void|int|String)\b|\b(?:typedef|struct|namespace)\s+[A-Za-z_]\w*"
    r"|=>|::|&&|\|\||!=|===|==|\+=|-=)",
    re.MULTILINE,
)
CODE_SYMBOL_CHARS = frozenset("{}[]<>;=/*\\|")
LATEX_CMD_RE = re.compile(r"\\[A-Za-z]{2,}|\$\$|\\begin\{|\\end\{")
MATH_OP_CHARS = frozenset("=<>±×÷∑∫∞≤≥≠≈√∂∇∀∃∈∉⊂⊃∪∩^_")
NUMERIC_TABLE_TOKEN_RE = re.compile(r"^(?:[|:\-=+]+|[\(\[\$€£]?\d+(?:[.,:/\-]\d+)*[%)\]]?)$")
BIB_MARKER_RE = re.compile(
    r"(?:\[\d{1,3}\]|\bdoi:\s*\S+|\b10\.\d{4,}/\S+|\bet\s+al\.|\bpp\.\s*\d+|\bvol\.\s*\d+"
    r"|\barXiv:\d{4}\.\d+|\bISBN\b|https?://\S+|\((?:19|20)\d{2}[a-z]?\)\.?)"
)
AUTHOR_INITIAL_RE = re.compile(r"\b[A-Z]\.,")


def count_words(text: str) -> int:
    """Count whitespace-separated words matching build_calibration_pool.py."""
    return len(text.split()) if text else 0


def length_bin_for_words(word_count: int) -> str:
    """Bucket word count into AD-16/AD-39 length bins."""
    if word_count < 0:
        raise ValueError(f"word_count must be >= 0, got {word_count}")
    if word_count < MIN_WORDS_SUPPORTED:
        return "under_150"
    if word_count < LONG_TEXT_WORDS:
        return "150_299"
    return "300_plus"


# ---------------------------------------------------------------------------
# Pre-scoring support gate (Step 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SupportCheckResult:
    supported: bool
    reason: str | None


def check_text_support(cleaned_text: str) -> SupportCheckResult:
    """Return whether cleaned text is supported English prose (vs code/math/tables/refs/non-English)."""
    if not isinstance(cleaned_text, str) or not cleaned_text.strip():
        return SupportCheckResult(False, "empty")

    text = cleaned_text.strip()
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return SupportCheckResult(False, "empty")
    n_non_space = len(non_space)
    tokens = text.split()
    n_tokens = len(tokens)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # 1. Mostly code (works on both raw multiline and unwrapped text).
    code_sym_ratio = sum(1 for ch in non_space if ch in CODE_SYMBOL_CHARS) / n_non_space
    code_hits = len(CODE_SYNTAX_RE.findall(text))
    code_hits_per_100w = code_hits / max(1.0, n_tokens / 100.0)
    code_lines = sum(
        1 for ln in lines if CODE_SYNTAX_RE.search(ln) or ln.endswith((";", "{", "}"))
    )
    if (
        (len(lines) >= 3 and code_lines / len(lines) >= 0.40)
        or code_sym_ratio >= 0.12
        or (code_hits >= 4 and code_hits_per_100w >= 6.0 and code_sym_ratio >= 0.03)
    ):
        return SupportCheckResult(False, "mostly_code")

    # 2. Mostly math / LaTeX.
    latex_hits = len(LATEX_CMD_RE.findall(text))
    math_op_ratio = sum(1 for ch in non_space if ch in MATH_OP_CHARS) / n_non_space
    if (
        (latex_hits >= 4 and (latex_hits / max(1.0, n_tokens / 100.0)) >= 3.0)
        or math_op_ratio >= 0.06
        or (latex_hits >= 2 and math_op_ratio >= 0.035)
    ):
        return SupportCheckResult(False, "mostly_math")

    # 3. Mostly tables / numeric grids.
    pipe_count = text.count("|")
    pipe_lines = sum(1 for ln in lines if ln.count("|") >= 2)
    tab_lines = sum(1 for ln in lines if ln.count("\t") >= 2)
    numeric_tok_ratio = sum(1 for tok in tokens if NUMERIC_TABLE_TOKEN_RE.match(tok)) / max(1, n_tokens)
    if (
        (len(lines) >= 3 and (pipe_lines / len(lines) >= 0.40 or tab_lines / len(lines) >= 0.40))
        or (pipe_count >= 8 and pipe_count / max(1, n_non_space) >= 0.015)
        or (n_tokens >= 20 and numeric_tok_ratio >= 0.45)
    ):
        return SupportCheckResult(False, "mostly_tables")

    # 4. Mostly bibliography / reference list.
    bib_hits = len(BIB_MARKER_RE.findall(text)) + len(AUTHOR_INITIAL_RE.findall(text))
    bib_lines = sum(
        1 for ln in lines if BIB_MARKER_RE.search(ln) and (AUTHOR_INITIAL_RE.search(ln) or re.match(r"^\[\d+\]", ln))
    )
    if (
        (len(lines) >= 3 and bib_lines / len(lines) >= 0.50)
        or (bib_hits >= 8 and (bib_hits / max(1.0, n_tokens / 25.0)) >= 2.2)
    ):
        return SupportCheckResult(False, "mostly_references")

    # 5. Non-English script or non-English Latin-script prose.
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if len(alpha_chars) < 20:
        return SupportCheckResult(False, "non_english_script")
    ascii_latin = sum(1 for ch in alpha_chars if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    if ascii_latin / len(alpha_chars) < 0.85:
        return SupportCheckResult(False, "non_english_script")

    alpha_words = [w.lower() for w in ALPHA_WORD_RE.findall(text)]
    if len(alpha_words) >= 20:
        fw_ratio = sum(1 for w in alpha_words if w in ENGLISH_FUNCTION_WORDS) / len(alpha_words)
        if fw_ratio < 0.08:
            return SupportCheckResult(False, "non_english_language")

    return SupportCheckResult(True, None)


# ---------------------------------------------------------------------------
# Post-hoc temperature scaling (Guo et al., ICML 2017)
# ---------------------------------------------------------------------------


def _extract_margins(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        margins = arr
    elif arr.ndim == 2 and arr.shape[1] == 2:
        margins = arr[:, 1] - arr[:, 0]
    else:
        raise ValueError(f"logits must be 1D or [N, 2], got shape {arr.shape}")
    if len(margins) == 0:
        raise ValueError("logits must be non-empty")
    if not np.isfinite(margins).all():
        raise ValueError("logits contain NaN or Inf")
    return margins


def _validate_binary_labels(y: np.ndarray | Sequence[int], n: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"y shape {arr.shape} does not match logits length {n}")
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError("y must contain only binary labels 0 and 1")
    return arr


def binary_nll(logits: np.ndarray | Sequence[float], y: np.ndarray | Sequence[int], *, temperature: float = 1.0) -> float:
    """Mean binary cross-entropy NLL at temperature T > 0."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    margins = _extract_margins(logits)
    labels = _validate_binary_labels(y, len(margins))
    scaled = margins / temperature
    return float(np.mean(np.logaddexp(0.0, scaled) - labels * scaled))


def fit_temperature(
    logits: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[int],
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Fit post-hoc temperature T > 0 minimizing validation binary NLL."""
    lo, hi = bounds
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError(f"invalid temperature bounds: {bounds}")
    margins = _extract_margins(logits)
    labels = _validate_binary_labels(y, len(margins))
    if len(np.unique(labels)) < 2:
        raise ValueError("fit_temperature requires both class 0 and class 1 in y")

    res = minimize_scalar(
        lambda t: binary_nll(margins, labels, temperature=float(t)),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(res.x)


def scaled_probabilities(logits: np.ndarray | Sequence[float], temperature: float) -> np.ndarray:
    """Apply temperature scaling to binary margins and return P(AI) in [0, 1]."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    margins = _extract_margins(logits)
    return np.asarray(expit(margins / temperature), dtype=np.float64)


def expected_calibration_error(
    probs: np.ndarray | Sequence[float], y: np.ndarray | Sequence[int], *, n_bins: int = 10
) -> float:
    """Standard L1 Expected Calibration Error over equal-width [0, 1] bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("probs must be a non-empty finite 1D array")
    if (p < 0.0).any() or (p > 1.0).any():
        raise ValueError("probs must lie in [0, 1]")
    labels = _validate_binary_labels(y, len(p))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p >= lo) & (p <= hi if idx == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(labels[mask].mean()) - float(p[mask].mean()))
    return float(ece)


# ---------------------------------------------------------------------------
# Length covariate standardization (Spec §2, Option 2A)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LengthCovariateStandardizer:
    """Linear location-scale standardization against log(word_count) fit strictly on cal."""

    a0: float
    a1: float
    b0: float
    b1: float
    sigma_floor: float
    u_min: float
    u_max: float

    @classmethod
    def fit(
        cls,
        scores: Sequence[float] | np.ndarray,
        word_counts: Sequence[int] | np.ndarray,
        *,
        robust: bool = False,
    ) -> "LengthCovariateStandardizer":
        """OLS location + log-abs-residual scale (v1), or robust=True: Theil-Sen location + constant MAD scale.

        The robust fit exists because a tight human bulk with a heavy upper tail (distilroberta logits) makes
        the OLS log-abs scale model shrink sigma with length, turning one long human outlier into a residual
        no short AI text can exceed at k = 0.
        """
        s = np.asarray(scores, dtype=np.float64)
        wc = np.asarray(word_counts, dtype=np.float64)
        if s.ndim != 1 or wc.ndim != 1 or len(s) == 0 or len(s) != len(wc):
            raise ValueError("scores and word_counts must be non-empty 1D arrays of equal length")
        if not np.isfinite(s).all():
            raise ValueError("scores contain NaN or Inf")
        if not np.isfinite(wc).all() or (wc < 1.0).any():
            raise ValueError("word_counts must be finite and >= 1")

        u = np.log(wc)
        u_min = float(u.min())
        u_max = float(u.max())
        u_mean = float(u.mean())
        u_centered = u - u_mean
        u_var = float(np.mean(u_centered * u_centered))

        if robust:
            if u_var < 1e-12:
                a1, a0 = 0.0, float(np.median(s))
            else:
                a1, a0, _, _ = (float(v) for v in theilslopes(s, u))
            mad = 1.4826 * float(np.median(np.abs(s - (a0 + a1 * u))))
            scale = max(mad, 0.10 * max(float(np.std(s)), 1e-6), 1e-6)
            return cls(a0=a0, a1=a1, b0=math.log(scale), b1=0.0, sigma_floor=scale, u_min=u_min, u_max=u_max)

        s_mean = float(s.mean())
        if u_var < 1e-12:
            a1 = 0.0
            a0 = s_mean
        else:
            a1 = float(np.mean(u_centered * (s - s_mean)) / u_var)
            a0 = float(s_mean - a1 * u_mean)

        residuals = s - (a0 + a1 * u)
        base_scale = max(float(np.std(residuals)), 1e-6)
        eps = max(0.05 * base_scale, 1e-6)
        sigma_floor = max(0.10 * base_scale, 1e-6)

        log_abs = np.log(np.abs(residuals) + eps)
        la_mean = float(log_abs.mean())
        if u_var < 1e-12:
            b1 = 0.0
            b0 = la_mean
        else:
            b1 = float(np.mean(u_centered * (log_abs - la_mean)) / u_var)
            b0 = float(la_mean - b1 * u_mean)

        return cls(
            a0=a0,
            a1=a1,
            b0=b0,
            b1=b1,
            sigma_floor=sigma_floor,
            u_min=u_min,
            u_max=u_max,
        )

    def predict_location_scale(self, word_count: int | float) -> tuple[float, float]:
        wc_f = float(word_count)
        if not math.isfinite(wc_f) or wc_f < 1.0:
            raise ValueError(f"word_count must be finite and >= 1, got {word_count!r}")
        u_clamped = min(max(math.log(wc_f), self.u_min), self.u_max)
        mu = self.a0 + self.a1 * u_clamped
        sigma = max(math.exp(self.b0 + self.b1 * u_clamped), self.sigma_floor)
        return float(mu), float(sigma)

    def transform_one(self, score: float, word_count: int | float) -> float:
        val = float(score)
        if not math.isfinite(val):
            raise ValueError(f"score must be finite, got {score!r}")
        mu, sigma = self.predict_location_scale(word_count)
        return float((val - mu) / sigma)

    def transform(
        self,
        scores: Sequence[float] | np.ndarray,
        word_counts: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        wc = np.asarray(word_counts, dtype=np.float64)
        if s.ndim != 1 or wc.ndim != 1 or len(s) != len(wc):
            raise ValueError("scores and word_counts must be 1D arrays of equal length")
        if len(s) == 0:
            return np.empty(0, dtype=np.float64)
        if not np.isfinite(s).all():
            raise ValueError("scores contain NaN or Inf")
        if not np.isfinite(wc).all() or (wc < 1.0).any():
            raise ValueError("word_counts must be finite and >= 1")
        u_clamped = np.clip(np.log(wc), self.u_min, self.u_max)
        mu = self.a0 + self.a1 * u_clamped
        sigma = np.maximum(np.exp(self.b0 + self.b1 * u_clamped), self.sigma_floor)
        return (s - mu) / sigma

    def to_dict(self) -> dict[str, float]:
        return {
            "a0": float(self.a0),
            "a1": float(self.a1),
            "b0": float(self.b0),
            "b1": float(self.b1),
            "sigma_floor": float(self.sigma_floor),
            "u_min": float(self.u_min),
            "u_max": float(self.u_max),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LengthCovariateStandardizer":
        return cls(
            a0=float(data["a0"]),
            a1=float(data["a1"]),
            b0=float(data["b0"]),
            b1=float(data["b1"]),
            sigma_floor=float(data["sigma_floor"]),
            u_min=float(data["u_min"]),
            u_max=float(data["u_max"]),
        )


# ---------------------------------------------------------------------------
# Three-stratum Mondrian split-conformal p-values (Zhu et al., ACL 2025)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformalPValue:
    p_value: float
    n_cal: int
    ge_count: int
    bucket: str
    standardized_score: float


def min_cal_size_for_alpha(alpha: float) -> int:
    """Minimum calibration n so k = 0 yields p = 1/(n+1) <= alpha."""
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return max(1, math.ceil(1.0 / alpha - 1e-12) - 1)


class MondrianConformalCalibrator:
    """Exact split-conformal p-value lookup across stratum and global pools (raw or log-length standardized)."""

    def __init__(
        self,
        *,
        global_raw_scores: np.ndarray,
        global_cov_scores: np.ndarray,
        global_standardizer: LengthCovariateStandardizer,
        stratum_raw_scores: dict[str, np.ndarray],
        stratum_cov_scores: dict[str, np.ndarray],
        stratum_standardizers: dict[str, LengthCovariateStandardizer],
    ) -> None:
        if len(global_raw_scores) == 0:
            raise ValueError("global_raw_scores must be non-empty")
        self.global_raw_scores = np.sort(np.asarray(global_raw_scores, dtype=np.float64))
        self.global_cov_scores = np.sort(np.asarray(global_cov_scores, dtype=np.float64))
        self.global_standardizer = global_standardizer
        self.stratum_raw_scores = {
            k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in stratum_raw_scores.items() if len(v) > 0
        }
        self.stratum_cov_scores = {
            k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in stratum_cov_scores.items() if len(v) > 0
        }
        self.stratum_standardizers = dict(stratum_standardizers)

    @classmethod
    def from_records(
        cls,
        scores: Sequence[float] | np.ndarray,
        strata: Sequence[str],
        word_counts: Sequence[int] | np.ndarray,
        *,
        min_words: int = MIN_WORDS_SUPPORTED,
        robust: bool = False,
    ) -> "MondrianConformalCalibrator":
        arr = np.asarray(scores, dtype=np.float64)
        wc = np.asarray(word_counts, dtype=np.int64)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError("scores must be a non-empty 1D array")
        if not np.isfinite(arr).all():
            raise ValueError("calibration scores contain NaN or Inf")
        if len(strata) != len(arr) or len(wc) != len(arr):
            raise ValueError("scores, strata, and word_counts must have equal length")
        if min_words < 1:
            raise ValueError(f"min_words must be >= 1, got {min_words}")
        if (wc < min_words).any():
            below = int((wc < min_words).sum())
            raise ValueError(
                f"calibration records contain {below} docs under min_words={min_words}; "
                "filter calibration pool to >= 150 words per AD-16 spec"
            )

        global_std = LengthCovariateStandardizer.fit(arr, wc, robust=robust)
        global_cov = global_std.transform(arr, wc)

        by_stratum_idx: dict[str, list[int]] = {}
        for i, st in enumerate(strata):
            by_stratum_idx.setdefault(str(st), []).append(i)

        stratum_raw: dict[str, np.ndarray] = {}
        stratum_cov: dict[str, np.ndarray] = {}
        stratum_std: dict[str, LengthCovariateStandardizer] = {}
        for st, idxs in by_stratum_idx.items():
            idx_arr = np.asarray(idxs, dtype=np.int64)
            st_scores = arr[idx_arr]
            st_wc = wc[idx_arr]
            std = LengthCovariateStandardizer.fit(st_scores, st_wc, robust=robust)
            stratum_raw[st] = st_scores
            stratum_cov[st] = std.transform(st_scores, st_wc)
            stratum_std[st] = std

        return cls(
            global_raw_scores=arr,
            global_cov_scores=global_cov,
            global_standardizer=global_std,
            stratum_raw_scores=stratum_raw,
            stratum_cov_scores=stratum_cov,
            stratum_standardizers=stratum_std,
        )

    def p_value(
        self,
        score: float,
        *,
        stratum: str | None,
        word_count: int | None = None,
        mode: ConformalMode = "stratum_covariate",
    ) -> ConformalPValue:
        """Compute exact split-conformal p = (1 + #{cal >= r}) / (n + 1).

        `stratum` is the genre the user picked (no router, no default); global modes ignore it.
        """
        val = float(score)
        if not math.isfinite(val):
            raise ValueError(f"score must be finite, got {score!r}")
        if mode not in CONFORMAL_MODES:
            raise ValueError(f"unknown calibration mode {mode!r}; expected one of {CONFORMAL_MODES}")

        if mode == "global_raw":
            cal_sorted = self.global_raw_scores
            r_val = val
            bucket = "global_raw"
        elif mode == "global_covariate":
            if word_count is None:
                raise ValueError("word_count is required for mode='global_covariate'")
            cal_sorted = self.global_cov_scores
            r_val = self.global_standardizer.transform_one(val, word_count)
            bucket = "global_covariate"
        else:
            if stratum is None or stratum not in self.stratum_raw_scores:
                raise ValueError(f"unknown stratum {stratum!r}; available={sorted(self.stratum_raw_scores)}")
            if mode == "stratum_raw":
                cal_sorted = self.stratum_raw_scores[stratum]
                r_val = val
                bucket = f"{stratum}:raw"
            else:
                if word_count is None:
                    raise ValueError("word_count is required for mode='stratum_covariate'")
                cal_sorted = self.stratum_cov_scores[stratum]
                r_val = self.stratum_standardizers[stratum].transform_one(val, word_count)
                bucket = f"{stratum}:covariate"

        n_cal = len(cal_sorted)
        idx = int(np.searchsorted(cal_sorted, r_val, side="left"))
        ge_count = n_cal - idx
        p_val = (1 + ge_count) / (n_cal + 1)
        return ConformalPValue(
            p_value=float(p_val),
            n_cal=n_cal,
            ge_count=ge_count,
            bucket=bucket,
            standardized_score=float(r_val),
        )

    def to_dict(self) -> dict:
        return {
            "global_raw": self.global_raw_scores.tolist(),
            "global_cov": self.global_cov_scores.tolist(),
            "global_standardizer": self.global_standardizer.to_dict(),
            "stratum_raw": {k: v.tolist() for k, v in sorted(self.stratum_raw_scores.items())},
            "stratum_cov": {k: v.tolist() for k, v in sorted(self.stratum_cov_scores.items())},
            "stratum_standardizers": {k: v.to_dict() for k, v in sorted(self.stratum_standardizers.items())},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MondrianConformalCalibrator":
        return cls(
            global_raw_scores=np.asarray(data["global_raw"], dtype=np.float64),
            global_cov_scores=np.asarray(data["global_cov"], dtype=np.float64),
            global_standardizer=LengthCovariateStandardizer.from_dict(data["global_standardizer"]),
            stratum_raw_scores={k: np.asarray(v, dtype=np.float64) for k, v in data["stratum_raw"].items()},
            stratum_cov_scores={k: np.asarray(v, dtype=np.float64) for k, v in data["stratum_cov"].items()},
            stratum_standardizers={
                k: LengthCovariateStandardizer.from_dict(v) for k, v in data["stratum_standardizers"].items()
            },
        )


def _ge_counts(values: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """#{v in values : v >= q} for each query q."""
    srt = np.sort(values)
    return len(srt) - np.searchsorted(srt, queries, side="left")


class FisherCombinedConformal:
    """One conformal p-value for both families: rank the Fisher statistic -2(log p_Z + log p_T).

    Full-conformal, so it is exact given a fixed standardizer: per-family ranks are recomputed in the bag cal U {x} for every
    query, the Fisher product is formed for every bag member, and p = #{bag: product <= x's} / (n + 1).
    Inputs are each family's per-stratum calibration nonconformity scores (raw or length-standardized),
    paired by document. Ordering by the product p_Z * p_T equals ordering by the Fisher statistic.
    """

    def __init__(self, pairs_by_stratum: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self.cal: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for st, (rz, rt) in pairs_by_stratum.items():
            rz = np.asarray(rz, dtype=np.float64)
            rt = np.asarray(rt, dtype=np.float64)
            if rz.ndim != 1 or len(rz) == 0 or rz.shape != rt.shape:
                raise ValueError(f"stratum {st!r} needs paired non-empty 1D score arrays")
            self.cal[st] = (rz, rt, _ge_counts(rz, rz), _ge_counts(rt, rt))

    def p_value(self, r_z: float, r_t: float, *, stratum: str) -> float:
        if stratum not in self.cal:
            raise ValueError(f"unknown stratum {stratum!r}; available={sorted(self.cal)}")
        rz, rt, gz, gt = self.cal[stratum]
        n = len(rz)
        # Counts of bag members >= each value (self included); the query adds 1 where it is >= a cal value.
        cz = gz + (r_z >= rz)
        ct = gt + (r_t >= rt)
        qz = 1 + int((rz >= r_z).sum())
        qt = 1 + int((rt >= r_t).sum())
        return float((1 + int((cz * ct <= qz * qt).sum())) / (n + 1))


# ---------------------------------------------------------------------------
# Partial-Mahalanobis OOD gate (Kuznetsov et al., Findings of EMNLP 2024)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StratumOODModel:
    mean: np.ndarray
    projection: np.ndarray
    precision: np.ndarray
    threshold: float
    drop_top_k: int
    n_components: int
    quantile: float
    n_cal: int
    oof_exceed_rate: float


def _fit_partial_subspace(
    x: np.ndarray, *, drop_top_k: int, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean, partial-PCA projection (skipping top-k domain axes), and Ledoit-Wolf precision."""
    mu = x.mean(axis=0)
    centered = x - mu
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rank = vt.shape[0]
    if drop_top_k >= rank:
        raise ValueError(f"drop_top_k={drop_top_k} leaves no components for rank={rank}")
    end = min(rank, drop_top_k + n_components)
    proj = vt[drop_top_k:end]
    z = centered @ proj.T
    lw = LedoitWolf(assume_centered=True).fit(z)
    return mu, proj, np.asarray(lw.precision_, dtype=np.float64)


def _mahalanobis_batch(x: np.ndarray, mu: np.ndarray, proj: np.ndarray, precision: np.ndarray) -> np.ndarray:
    z = (x - mu) @ proj.T
    d2 = np.einsum("ij,jk,ik->i", z, precision, z)
    return np.sqrt(np.maximum(d2, 0.0))


class PartialMahalanobisOOD:
    """Per-stratum partial-Mahalanobis OOD detector calibrated via out-of-fold conformal quantiles."""

    def __init__(self, models: dict[str, StratumOODModel]) -> None:
        if not models:
            raise ValueError("models must be non-empty")
        dims = {int(m.mean.shape[0]) for m in models.values()}
        if len(dims) != 1:
            raise ValueError(f"inconsistent embedding dimensions across strata: {dims}")
        self.dim = next(iter(dims))
        self.models = dict(models)

    @classmethod
    def fit(
        cls,
        embeddings_by_stratum: dict[str, np.ndarray],
        *,
        groups_by_stratum: dict[str, Sequence[str]] | None = None,
        drop_top_k: int = 5,
        n_components: int = 64,
        quantile: float = 0.99,
        n_folds: int = 5,
        seed: int = 13,
    ) -> "PartialMahalanobisOOD":
        if drop_top_k < 0:
            raise ValueError(f"drop_top_k must be >= 0, got {drop_top_k}")
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        if not (0.0 < quantile < 1.0):
            raise ValueError(f"quantile must be in (0, 1), got {quantile}")
        if n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")

        models: dict[str, StratumOODModel] = {}
        for stratum, raw_x in embeddings_by_stratum.items():
            x = np.asarray(raw_x, dtype=np.float64)
            if x.ndim != 2 or x.shape[0] < n_folds + 2:
                raise ValueError(f"stratum {stratum!r} needs 2D array with >= {n_folds + 2} rows, got {x.shape}")
            if not np.isfinite(x).all():
                raise ValueError(f"stratum {stratum!r} embeddings contain NaN or Inf")

            groups = None if groups_by_stratum is None else groups_by_stratum.get(stratum)
            if groups is not None:
                if len(groups) != len(x):
                    raise ValueError(f"groups length {len(groups)} != embeddings length {len(x)} for {stratum!r}")
                unique_g = len(set(groups))
                if unique_g >= n_folds:
                    splitter = GroupKFold(n_splits=n_folds).split(x, groups=groups)
                else:
                    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(x)
            else:
                splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(x)

            # Out-of-fold calibration eliminates high-dimensional in-sample leverage shrinkage.
            oof_dists = np.empty(len(x), dtype=np.float64)
            for tr_idx, va_idx in splitter:
                mu_f, proj_f, prec_f = _fit_partial_subspace(
                    x[tr_idx], drop_top_k=drop_top_k, n_components=n_components
                )
                oof_dists[va_idx] = _mahalanobis_batch(x[va_idx], mu_f, proj_f, prec_f)

            sorted_oof = np.sort(oof_dists)
            rank_k = min(len(sorted_oof), math.ceil((len(sorted_oof) + 1) * quantile))
            thr = float(sorted_oof[rank_k - 1])
            oof_exceed = float((oof_dists > thr).mean())

            mu, proj, prec = _fit_partial_subspace(x, drop_top_k=drop_top_k, n_components=n_components)
            models[str(stratum)] = StratumOODModel(
                mean=mu,
                projection=proj,
                precision=prec,
                threshold=thr,
                drop_top_k=drop_top_k,
                n_components=int(proj.shape[0]),
                quantile=quantile,
                n_cal=len(x),
                oof_exceed_rate=oof_exceed,
            )
        return cls(models)

    def _get_model(self, stratum: str) -> StratumOODModel:
        if stratum not in self.models:
            raise ValueError(f"unknown stratum {stratum!r}; available={sorted(self.models)}")
        return self.models[stratum]

    def distance(self, embedding: np.ndarray | Sequence[float], stratum: str) -> float:
        m = self._get_model(stratum)
        vec = np.asarray(embedding, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] != self.dim:
            raise ValueError(f"expected 1D embedding of dim {self.dim}, got shape {vec.shape}")
        if not np.isfinite(vec).all():
            raise ValueError("embedding contains NaN or Inf")
        return float(_mahalanobis_batch(vec[None, :], m.mean, m.projection, m.precision)[0])

    def distances_batch(self, embeddings: np.ndarray, stratum: str) -> np.ndarray:
        m = self._get_model(stratum)
        mat = np.asarray(embeddings, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise ValueError(f"expected 2D embeddings of dim {self.dim}, got shape {mat.shape}")
        if not np.isfinite(mat).all():
            raise ValueError("embeddings contain NaN or Inf")
        return _mahalanobis_batch(mat, m.mean, m.projection, m.precision)

    def is_ood(self, embedding: np.ndarray | Sequence[float], stratum: str) -> tuple[bool, float, float]:
        m = self._get_model(stratum)
        dist = self.distance(embedding, stratum)
        return dist > m.threshold, dist, m.threshold

    def to_dict(self) -> dict:
        return {
            "dim": self.dim,
            "models": {
                k: {
                    "mean": m.mean.tolist(),
                    "projection": m.projection.tolist(),
                    "precision": m.precision.tolist(),
                    "threshold": m.threshold,
                    "drop_top_k": m.drop_top_k,
                    "n_components": m.n_components,
                    "quantile": m.quantile,
                    "n_cal": m.n_cal,
                    "oof_exceed_rate": m.oof_exceed_rate,
                }
                for k, m in sorted(self.models.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PartialMahalanobisOOD":
        models = {
            k: StratumOODModel(
                mean=np.asarray(v["mean"], dtype=np.float64),
                projection=np.asarray(v["projection"], dtype=np.float64),
                precision=np.asarray(v["precision"], dtype=np.float64),
                threshold=float(v["threshold"]),
                drop_top_k=int(v["drop_top_k"]),
                n_components=int(v["n_components"]),
                quantile=float(v["quantile"]),
                n_cal=int(v["n_cal"]),
                oof_exceed_rate=float(v["oof_exceed_rate"]),
            )
            for k, v in data["models"].items()
        }
        return cls(models)


# ---------------------------------------------------------------------------
# Four-output decision layer (Step 3, AD-09 + AD-16)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionConfig:
    min_words: int = MIN_WORDS_SUPPORTED
    long_text_words: int = LONG_TEXT_WORDS
    alpha_ai: float = 0.005
    alpha_short: float = 0.002
    alpha_edit: float = 0.005
    alpha_edit_support: float = 0.05
    alpha_no_signal: float = 0.20

    def __post_init__(self) -> None:
        if self.min_words < 1 or self.long_text_words <= self.min_words:
            raise ValueError(
                f"require 1 <= min_words < long_text_words, got ({self.min_words}, {self.long_text_words})"
            )
        for name in ("alpha_ai", "alpha_short", "alpha_edit", "alpha_edit_support", "alpha_no_signal"):
            val = getattr(self, name)
            if not math.isfinite(val) or not (0.0 < val < 1.0):
                raise ValueError(f"{name} must be in (0, 1), got {val}")


@dataclass(frozen=True)
class VerdictResult:
    verdict: str
    reason: str
    word_count: int
    length_bin: str
    scores_displayed: bool
    p_z: float | None
    p_t: float | None
    p_e: float | None
    ood_distance: float | None
    ood_threshold: float | None
    integrity_notice: bool
    integrity_message: str | None
    p_comb: float | None = None


def _validate_p_value(name: str, val: float | None) -> float:
    if val is None or not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"{name} must be finite in (0, 1], got {val!r}")
    return float(val)


def decide_verdict(
    text: str,
    *,
    p_z: float | None,
    p_t: float | None,
    p_e: float | None = None,
    p_comb: float | None = None,
    ood_flagged: bool = False,
    ood_distance: float | None = None,
    ood_threshold: float | None = None,
    hygiene_report: hygiene.HygieneReport | None = None,
    config: DecisionConfig = DecisionConfig(),
) -> VerdictResult:
    """Apply pre-scoring gates and four-output cross-family conformal decision rules.

    With `p_comb` (Fisher-combined p-value) only `AI-generated` uses it (`p_comb <= alpha` for the length bin);
    `No strong AI signal` and edit support still use each family's own p-value.
    """
    report = hygiene.clean_hygiene(text) if hygiene_report is None else hygiene_report
    cleaned = report.cleaned_text
    wc = count_words(cleaned)
    lbin = length_bin_for_words(wc)

    # Step 1 runs on Step 0 cleaned text so homoglyph/zero-width obfuscation cannot bypass into Not supported.
    support = check_text_support(cleaned)
    if not support.supported:
        return VerdictResult(
            verdict=VERDICT_NOT_SUPPORTED,
            reason=support.reason or "unsupported",
            word_count=wc,
            length_bin=lbin,
            scores_displayed=False,
            p_z=None,
            p_t=None,
            p_e=None,
            ood_distance=ood_distance,
            ood_threshold=ood_threshold,
            integrity_notice=report.integrity_notice,
            integrity_message=report.integrity_message,
        )

    if wc < config.min_words:
        return VerdictResult(
            verdict=VERDICT_INSUFFICIENT_TEXT,
            reason="under_min_words",
            word_count=wc,
            length_bin=lbin,
            scores_displayed=False,
            p_z=None,
            p_t=None,
            p_e=None,
            ood_distance=ood_distance,
            ood_threshold=ood_threshold,
            integrity_notice=report.integrity_notice,
            integrity_message=report.integrity_message,
        )

    if ood_flagged:
        return VerdictResult(
            verdict=VERDICT_INCONCLUSIVE_OOD,
            reason="ood_mahalanobis",
            word_count=wc,
            length_bin=lbin,
            scores_displayed=False,
            p_z=None,
            p_t=None,
            p_e=None,
            ood_distance=ood_distance,
            ood_threshold=ood_threshold,
            integrity_notice=report.integrity_notice,
            integrity_message=report.integrity_message,
        )

    pz = _validate_p_value("p_z", p_z)
    pt = _validate_p_value("p_t", p_t)
    pe = None if p_e is None else _validate_p_value("p_e", p_e)
    pc = None if p_comb is None else _validate_p_value("p_comb", p_comb)

    def ai_flag(alpha: float) -> bool:
        return pc <= alpha if pc is not None else (pz <= alpha and pt <= alpha)

    if wc < config.long_text_words:
        if ai_flag(config.alpha_short):
            verdict = VERDICT_AI_GENERATED
            reason = "fisher_combined_short" if pc is not None else "cross_family_short_agreement"
        elif pz > config.alpha_no_signal and pt > config.alpha_no_signal:
            verdict, reason = VERDICT_NO_STRONG_SIGNAL, "both_above_no_signal"
        else:
            verdict, reason = VERDICT_INCONCLUSIVE, "short_text_abstention"
    else:
        if ai_flag(config.alpha_ai):
            verdict = VERDICT_AI_GENERATED
            reason = "fisher_combined" if pc is not None else "cross_family_agreement"
        elif pe is not None and pe <= config.alpha_edit and (
            pz <= config.alpha_edit_support or pt <= config.alpha_edit_support
        ):
            verdict, reason = VERDICT_AI_EDITED, "edit_head_with_family_support"
        elif pz > config.alpha_no_signal and pt > config.alpha_no_signal:
            verdict, reason = VERDICT_NO_STRONG_SIGNAL, "both_above_no_signal"
        else:
            verdict, reason = VERDICT_INCONCLUSIVE, "disagreement_or_borderline"

    return VerdictResult(
        verdict=verdict,
        reason=reason,
        word_count=wc,
        length_bin=lbin,
        scores_displayed=True,
        p_z=pz,
        p_t=pt,
        p_e=pe,
        ood_distance=ood_distance,
        ood_threshold=ood_threshold,
        integrity_notice=report.integrity_notice,
        integrity_message=report.integrity_message,
        p_comb=pc,
    )
