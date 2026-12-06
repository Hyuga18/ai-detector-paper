"""Unified zero-shot scoring primitives (AD-44).

Computes three complementary zero-shot families from a single observer/performer forward pass:
  1. Binoculars (Hans et al., ICML 2024): -log_ppl(performer) / x_ppl(observer, performer)
  2. Fast-DetectGPT analytic conditional probability curvature (Bao et al., ICLR 2024):
     cross-model (observer ref, performer score) plus white-box base and instruct variants
  3. Single-pass Lastde-inspired heuristics adapted from Xu et al. (ICLR 2025):
     temporal complexity (Multi-Scale Diversity Entropy) of mean-centered performer token
     log-likelihoods, aggregated with `np.mean` across scales (`embed_size=4, epsilon=8,
     tau_prime=15`) rather than the paper's dispersion aggregation. Combined in one pass as
     `lastde_inst = mean_ll_inst / (1.0 + agg_mde)` and
     `lastde_plus = fast_detect_inst / (1.0 + agg_mde)` (no multi-sample conditional token
     resampling as in paper Lastde++). Note: `mean_ll_inst <= 0` while `fast_detect_inst`
     is signed, so larger `agg_mde` pushes `lastde_inst` and negative `fast_detect_inst`
     upward toward 0, while shrinking positive `fast_detect_inst` downward toward 0.

All scores are oriented so higher values indicate stronger AI signal.
"""
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import torch

SCORE_COLS = (
    "binoculars",
    "fast_detect_pair",
    "fast_detect_base",
    "fast_detect_inst",
    "lastde_inst",
    "lastde_plus",
    "agg_mde",
    "mean_ll_inst",
)

PRIMARY_STATS = (
    "binoculars",
    "fast_detect_pair",
    "fast_detect_base",
    "fast_detect_inst",
    "lastde_inst",
    "lastde_plus",
)


def _validate_logits_and_target(lo: torch.Tensor, lp: torch.Tensor, target: torch.Tensor) -> int:
    """Validate aligned [T, V] logits and 1D integer target indices; return shared vocab size."""
    if lo.ndim != 2 or lp.ndim != 2 or target.ndim != 1:
        raise ValueError(
            f"expected 2D logits and 1D target, got lo={tuple(lo.shape)}, lp={tuple(lp.shape)}, target={tuple(target.shape)}"
        )
    if lo.size(0) != lp.size(0) or lo.size(0) != target.size(0):
        raise ValueError(
            f"sequence length mismatch: lo={lo.size(0)}, lp={lp.size(0)}, target={target.size(0)}"
        )
    vocab = min(int(lo.size(-1)), int(lp.size(-1)))
    if vocab < 1:
        raise ValueError(f"vocab size must be >= 1, got {vocab}")
    if target.numel() > 0:
        if target.dtype.is_floating_point or target.dtype == torch.bool:
            raise ValueError(f"target must have integer dtype, got {target.dtype}")
        t_min = int(target.min().item())
        t_max = int(target.max().item())
        if t_min < 0 or t_max >= vocab:
            raise ValueError(f"target index out of clipped vocab range [0, {vocab}): min={t_min}, max={t_max}")
    return vocab


def _accum_fast_detect(
    probs_ref: torch.Tensor, lprobs_score: torch.Tensor, ll: torch.Tensor
) -> tuple[float, float, float]:
    """Return (numerator_sum, centered_variance_sum, mean_sum) over one token chunk."""
    mean_ref = (probs_ref * lprobs_score).sum(dim=-1)
    diff = lprobs_score - mean_ref[:, None]
    diff.square_()
    var_ref = (probs_ref * diff).sum(dim=-1).clamp_min(0.0)
    mean_sum = float(mean_ref.sum().item())
    return float(ll.sum().item()) - mean_sum, float(var_ref.sum().item()), mean_sum


def fast_detect_analytic(logits_ref: torch.Tensor, logits_score: torch.Tensor, target: torch.Tensor) -> float:
    """Exact analytical conditional probability curvature (Bao et al., ICLR 2024)."""
    vocab = _validate_logits_and_target(logits_ref, logits_score, target)
    if target.numel() == 0:
        return 0.0
    lprobs_score = torch.log_softmax(logits_score[:, :vocab].float(), dim=-1)
    probs_ref = torch.softmax(logits_ref[:, :vocab].float(), dim=-1)
    ll = lprobs_score.gather(dim=-1, index=target[:, None]).squeeze(-1)
    num, total_var, _ = _accum_fast_detect(probs_ref, lprobs_score, ll)
    if total_var <= 1e-12:
        return 0.0
    return float(num / math.sqrt(total_var))


def multiscale_diversity_entropy(
    seq: np.ndarray, embed_size: int = 4, epsilon: int = 8, tau_prime: int = 15
) -> float:
    """Normalized Multi-Scale Diversity Entropy of a mean-centered token log-likelihood sequence."""
    if embed_size < 2 or epsilon < 2 or tau_prime < 1:
        raise ValueError(f"invalid MDE params: embed_size={embed_size}, epsilon={epsilon}, tau_prime={tau_prime}")
    arr = np.asarray(seq, dtype=np.float64)
    if not np.isfinite(arr).all():
        return float("nan")
    n = len(arr)
    max_scale = min(tau_prime, n // (embed_size + 1))
    if max_scale < 1:
        return 1.0
    # Center and unit-scale fluctuations so delay-vector cosines span [-1, 1] and stay
    # well above norm underflow even for small non-zero amplitudes.
    centered = arr - arr.mean()
    std = float(np.std(centered))
    if std <= 1e-12:
        return 0.0
    centered = centered / std

    log_eps = math.log(epsilon)
    entropies: list[float] = []
    for tau in range(1, max_scale + 1):
        n_blocks = n // tau
        y = centered[: n_blocks * tau].reshape(n_blocks, tau).mean(axis=1)
        windows = sliding_window_view(y, embed_size)
        a, b = windows[:-1], windows[1:]
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid = norms > 1e-12
        if not np.any(valid):
            continue
        cos = np.clip((a[valid] * b[valid]).sum(axis=1) / norms[valid], -1.0, 1.0)
        counts, _ = np.histogram(cos, bins=epsilon, range=(-1.0, 1.0))
        nz = counts[counts > 0]
        probs = nz / nz.sum()
        entropies.append(float(-(probs * np.log(probs)).sum() / log_eps))
    return float(np.mean(entropies)) if entropies else 0.0


def score_logits_bundle(
    lo: torch.Tensor, lp: torch.Tensor, target: torch.Tensor, *, token_chunk_size: int = 128
) -> dict[str, float]:
    """Extract Binoculars, Fast-DetectGPT (3 variants), and Lastde-inspired metrics from aligned [T, V] logits."""
    if token_chunk_size < 1:
        raise ValueError(f"token_chunk_size must be >= 1, got {token_chunk_size}")
    vocab = _validate_logits_and_target(lo, lp, target)
    total_tokens = int(target.numel())
    if total_tokens == 0:
        return {k: math.nan for k in SCORE_COLS}

    ll_inst_chunks: list[np.ndarray] = []
    x_ppl_sum = 0.0
    pair_num = pair_var = 0.0
    base_num = base_var = 0.0
    inst_num = inst_var = 0.0

    for start in range(0, total_tokens, token_chunk_size):
        end = min(start + token_chunk_size, total_tokens)
        t_c = target[start:end]
        lo_log = torch.log_softmax(lo[start:end, :vocab].float(), dim=-1)
        lp_log = torch.log_softmax(lp[start:end, :vocab].float(), dim=-1)
        lo_prob = lo_log.exp()

        ll_inst_c = lp_log.gather(dim=-1, index=t_c[:, None]).squeeze(-1)
        ll_base_c = lo_log.gather(dim=-1, index=t_c[:, None]).squeeze(-1)
        ll_inst_chunks.append(ll_inst_c.detach().cpu().numpy().astype(np.float64))

        pn, pv, pm = _accum_fast_detect(lo_prob, lp_log, ll_inst_c)
        bn, bv, _ = _accum_fast_detect(lo_prob, lo_log, ll_base_c)
        # x_ppl = -E_{lo}[log p_lp] = -mean_ref; reuse pair mean_sum to skip an extra [chunk, V] reduction.
        x_ppl_sum -= pm
        pair_num += pn
        pair_var += pv
        base_num += bn
        base_var += bv
        del lo_prob, lo_log, ll_base_c

        lp_prob = lp_log.exp()
        in_, iv, _ = _accum_fast_detect(lp_prob, lp_log, ll_inst_c)
        inst_num += in_
        inst_var += iv
        del lp_prob, lp_log, ll_inst_c

    ll_np = np.concatenate(ll_inst_chunks)
    mean_ll = float(ll_np.mean())
    log_ppl = -mean_ll
    x_ppl = max(x_ppl_sum / total_tokens, 1e-12)
    bino = float(-(log_ppl / x_ppl))

    fd_pair = pair_num / math.sqrt(pair_var) if pair_var > 1e-12 else 0.0
    fd_base = base_num / math.sqrt(base_var) if base_var > 1e-12 else 0.0
    fd_inst = inst_num / math.sqrt(inst_var) if inst_var > 1e-12 else 0.0

    # Single-pass Lastde heuristics (see module docstring for differences from Xu et al., ICLR 2025).
    agg_mde = multiscale_diversity_entropy(ll_np)
    lastde_inst = float(mean_ll / (1.0 + agg_mde))
    lastde_plus = float(fd_inst / (1.0 + agg_mde))

    return {
        "binoculars": bino,
        "fast_detect_pair": fd_pair,
        "fast_detect_base": fd_base,
        "fast_detect_inst": fd_inst,
        "lastde_inst": lastde_inst,
        "lastde_plus": lastde_plus,
        "agg_mde": agg_mde,
        "mean_ll_inst": mean_ll,
    }


@torch.no_grad()
def score_texts_with_pair(
    texts: list[str],
    tok,
    obs,
    perf,
    *,
    device: str,
    batch_size: int = 4,
    max_length: int = 512,
    progress_every: int = 200,
    token_chunk_size: int = 128,
    empty_cache_every: int = 25,
) -> pd.DataFrame:
    """Score texts in length-sorted right-padded mini-batches matching batch_size=1 within float tolerance."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not texts:
        return pd.DataFrame(columns=list(SCORE_COLS))
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token_id = tok.eos_token_id
    has_padding_side = hasattr(tok, "padding_side")
    prev_padding_side = tok.padding_side if has_padding_side else None
    tok.padding_side = "right"
    is_mps = str(device).startswith("mps")

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results: list[dict[str, float] | None] = [None] * len(texts)
    done = 0

    try:
        for batch_idx, start in enumerate(range(0, len(order), batch_size), start=1):
            idxs = order[start : start + batch_size]
            batch_texts = [texts[i] for i in idxs]
            enc = tok(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            )
            ids = enc["input_ids"]
            mask = enc["attention_mask"]
            if ids.size(1) < 2:
                for orig_idx in idxs:
                    results[orig_idx] = {k: math.nan for k in SCORE_COLS}
            else:
                ids = ids.to(device)
                mask = mask.to(device)
                lo_all = obs(input_ids=ids, attention_mask=mask, use_cache=False).logits
                lp_all = perf(input_ids=ids, attention_mask=mask, use_cache=False).logits

                for b, orig_idx in enumerate(idxs):
                    real_len = int(mask[b].sum().item())
                    if real_len < 2:
                        results[orig_idx] = {k: math.nan for k in SCORE_COLS}
                    else:
                        results[orig_idx] = score_logits_bundle(
                            lo_all[b, : real_len - 1],
                            lp_all[b, : real_len - 1],
                            ids[b, 1:real_len],
                            token_chunk_size=token_chunk_size,
                        )
                del lo_all, lp_all
            del ids, mask, enc
            if is_mps and empty_cache_every > 0 and batch_idx % empty_cache_every == 0:
                torch.mps.empty_cache()

            done += len(idxs)
            if progress_every > 0 and (done % progress_every < batch_size or done == len(texts)):
                print(f"  scored {done}/{len(texts)}")
    finally:
        if has_padding_side:
            tok.padding_side = prev_padding_side
        elif hasattr(tok, "padding_side"):
            delattr(tok, "padding_side")

    return pd.DataFrame(results, columns=list(SCORE_COLS))
