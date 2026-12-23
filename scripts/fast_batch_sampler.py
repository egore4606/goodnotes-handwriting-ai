#!/usr/bin/env python3
"""
Fast GPU-Batched Autoregressive Sampler + Attention & Class-Calibrated Geometry Diagnostics (v9).

Key upgrades:
  1. Pure vectorized GPU batched sampling (B=8..32 candidates in parallel with analytical correlated
     bivariate normal sampling — zero per-step CPU MultivariateNormal calls, ~10x faster!).
  2. Supports decoupled `pi_bias` (mixture sharpness) and `sd_bias` (coordinate noise scale),
     plus standard `bias` compatibility and optional GPU-batched style priming.
  3. Repaired v9 stopping rule:
       - Requires the final real character to have received attention (`last_real_seen`) before stopping.
       - Prefers genuine pen-lift (`ef > 0.5`) after reaching the trailing space (`natural_end`).
       - Raises emergency timeout from 10 -> 45 steps (`forced_end`) so 20-35 step final strokes
         on digits/punctuation/letters are NEVER chopped mid-stroke!
       - Classifies `termination_reason` (`natural_end` / `forced_end` / `max_steps`) and heavily
         penalizes non-natural terminations in candidate ranking.
  4. True full-window prefix attention normalization BEFORE slicing suffix (`phi_norm_full[:, offset:]`),
     exposing weak suffix starts / prefix hang-ups via `mean_suffix_mass` instead of hiding them.
  5. Text-regime-calibrated geometry priors (`prose` vs `numeric` vs `reference`) so genuine
     digit-heavy prices, dates, and parenthesized citations are scored accurately instead of rejected.
  6. Unbiased MDN self-NLL diagnostics (`mean_mdn_nll`, `p95_mdn_nll`) computed on-GPU for free,
     plus `rebase_primed_offsets()` and optional `include_raw=True` for lossless RFT & CTC scoring.
"""

import hashlib
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "pytorch-hst"))

from handwriting_synthesis.data import flatten_strokes, to_absolute_coordinates, to_offsets, to_strokes
from handwriting_synthesis.sampling import HandwritingSynthesizer

_REF_TOKEN_RE = re.compile(r"\b(vgl|cf|ff|bzw|nr|abs|art|kap|abb|tab)\b|[()\[\];/]", re.IGNORECASE)
_REF_ABBREV_RE = re.compile(r"\b([szl]|no|pp)\.\s*\d", re.IGNORECASE)
_PRICE_RE = re.compile(r"(?<!\d)(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2}(?!\d)")


def text_contains_price(text: str) -> bool:
    """Detect explicit German decimal prices like 19,99 or 1.249,00."""
    return bool(_PRICE_RE.search(text or ""))


def classify_text_regime(text: str) -> str:
    """
    Classify line text into 'numeric', 'reference', or 'prose' for calibrated geometry & prime routing.
    Prioritizes explicit price patterns for short price lines while keeping full prose sentences
    containing a price in 'prose' geometry (use `text_contains_price` for numeric budget/CTC scoring).
    """
    s = text.strip()
    if not s:
        return "prose"
    no_sp = [c for c in s if not c.isspace()]
    n_tot = max(1, len(no_sp))
    n_dig = sum(c.isdigit() for c in no_sp)
    n_alpha = sum(c.isalpha() for c in no_sp)
    n_punct = sum(c in ".,:;()/-%€$'\"" for c in no_sp)

    has_price = text_contains_price(s)
    has_ref = bool(_REF_TOKEN_RE.search(s) or _REF_ABBREV_RE.search(s))
    has_parens = ("(" in s) or (")" in s)

    # Explicit price phrases (short labels / totals / discounts) route directly to numeric BEFORE ref/prose!
    if has_price and ((n_dig / n_tot) >= 0.20 or n_alpha <= 16):
        return "numeric"
    # Citations, parenthesized notes, abbreviations with punctuation/digits
    if has_ref and (has_parens or n_alpha >= 3):
        return "reference"
    # Pure or strongly numeric lines (prices, dates, times, percentages, measurements)
    if n_dig >= 2 and ((n_dig / n_tot) >= 0.25 or (n_alpha <= 4 and not has_parens)):
        return "numeric"
    if has_ref or (n_dig >= 1 and n_punct >= 3):
        return "reference"
    return "prose"


def build_multi_bias_schedule(
    num_candidates: int,
    regime: str = "prose",
    contains_price: bool = False,
    center_bias: float = 1.18,
) -> Tuple[List[float], List[float]]:
    """
    Build Astra's regime-aware vectorized multi-bias (pi_bias, sd_bias) schedule of length B.
    Shifts relative to `center_bias` (default 1.18) so user neatness controls stay responsive.
    """
    B = max(1, int(num_candidates))
    delta = float(center_bias) - 1.18
    is_hard = (regime in ("numeric", "reference")) or bool(contains_price)

    if is_hard:
        # Target ratio for B=16: 6*(1.18,1.18) + 4*(1.05,1.00) + 4*(1.25,1.10) + 2*(0.95,1.15)
        tiers = [
            (1.18, 1.18, 6.0 / 16.0),
            (1.05, 1.00, 4.0 / 16.0),
            (1.25, 1.10, 4.0 / 16.0),
            (0.95, 1.15, 2.0 / 16.0),
        ]
    else:
        # Target ratio for B=12: 6*(1.18,1.18) + 3*(1.05,1.00) + 3*(1.25,1.10)
        tiers = [
            (1.18, 1.18, 6.0 / 12.0),
            (1.05, 1.00, 3.0 / 12.0),
            (1.25, 1.10, 3.0 / 12.0),
        ]

    counts = [int(round(B * frac)) for _, _, frac in tiers]
    # Guarantee exact total == B while keeping tier 0 primary
    counts[0] = max(1, counts[0] + (B - sum(counts)))
    while sum(counts) > B:
        for idx in range(len(counts) - 1, -1, -1):
            if counts[idx] > (1 if idx == 0 else 0) and sum(counts) > B:
                counts[idx] -= 1
    while sum(counts) < B:
        counts[0] += 1

    pi_list: List[float] = []
    sd_list: List[float] = []
    for (p0, s0, _), cnt in zip(tiers, counts):
        p_val = float(np.clip(p0 + delta, 0.25, 2.25))
        s_val = float(np.clip(s0 + delta, 0.25, 2.25))
        pi_list.extend([p_val] * cnt)
        sd_list.extend([s_val] * cnt)
    return pi_list[:B], sd_list[:B]


def rebase_primed_offsets_with_trim(seq_raw: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Convert a primed model-space (dx, dy, eos) sequence into a standalone unprimed-compatible
    model-space offset sequence matching `to_offsets(flatten_strokes(...))`, and return the
    exact number of leading stray EOS steps trimmed so `phi` and `nll` stay aligned!
    """
    arr = np.asarray(seq_raw, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 3:
        return np.zeros((0, 3), dtype=np.float32), 0

    n_trimmed = 0
    while len(arr) > 2 and arr[0, 2] > 0.5:
        arr = arr[1:]
        n_trimmed += 1

    arr[0, 0] = 0.0
    arr[0, 1] = 0.0
    arr[-1, 2] = 1.0
    return arr, n_trimmed


def rebase_primed_offsets(seq_raw: np.ndarray) -> np.ndarray:
    """Backwards-compatible wrapper around `rebase_primed_offsets_with_trim`."""
    arr, _ = rebase_primed_offsets_with_trim(seq_raw)
    return arr


def _offsets_to_strokes_keep_dots(seq_raw: np.ndarray) -> List[List[Tuple[float, float]]]:
    """Convert raw (dx, dy, eos) offsets to strokes while preserving 1-point dots as tiny 2-pt strokes."""
    abs_pts = to_absolute_coordinates(seq_raw.tolist())
    raw_strokes = to_strokes(abs_pts)
    out: List[List[Tuple[float, float]]] = []
    for st in raw_strokes:
        if len(st) >= 2:
            out.append([(float(p[0]), float(p[1])) for p in st])
        elif len(st) == 1:
            x0, y0 = float(st[0][0]), float(st[0][1])
            # Preserve genuine single-point i-dot / umlaut dot as a tiny 3-model-unit (~0.5px) stroke
            out.append([(x0, y0), (x0 + 2.5, y0 + 1.0)])
    return out


def analyze_candidate(
    text: str,
    seq_raw: np.ndarray,
    phi_mat: np.ndarray,
    strokes: List[List[Tuple[float, float]]],
    completed: bool,
    termination_reason: Optional[str] = None,
    mean_mdn_nll: Optional[float] = None,
    p95_mdn_nll: Optional[float] = None,
    was_primed: bool = False,
    already_rebased: bool = False,
) -> Dict:
    """
    Compute attention-health and text-regime-calibrated geometry diagnostics.
    `phi_mat` shape: (T, U_gen) where U_gen = len(text) + 1 (trailing space).
    When generated by v9/v10 `sample_batch_gpu`, `phi_mat` rows are already normalized over `U_full`
    BEFORE slicing off any prime prefix, so `phi_mat.sum(axis=1)` equals true suffix attention mass!
    """
    T, U = phi_mat.shape
    n_chars = max(1, len(text))
    n_strokes = len(strokes)
    regime = classify_text_regime(text)
    has_price = text_contains_price(text)

    if termination_reason is None:
        termination_reason = "natural_end" if completed else "max_steps"

    # Handle both pre-normalized full-window phi (v9) and legacy unnormalized phi gracefully
    phi_sum = phi_mat.sum(axis=1, keepdims=True)
    if T > 0 and float(phi_sum.max()) > 1.02:
        # Legacy caller passed unnormalized phi
        phi_true = phi_mat / np.maximum(phi_sum, 1e-6)
        suffix_mass = np.ones(T, dtype=np.float32)
    else:
        phi_true = phi_mat
        suffix_mass = phi_sum[:, 0]

    # Mean suffix attention mass after initial 10 transition steps (exposes prefix hang-ups!)
    if T > 12:
        mean_suffix_mass = float(suffix_mass[10:].mean())
        start_suffix_mass = float(suffix_mass[: min(15, T)].max())
    elif T > 0:
        mean_suffix_mass = float(suffix_mass.mean())
        start_suffix_mass = float(suffix_mass.max())
    else:
        mean_suffix_mass = 0.0
        start_suffix_mass = 0.0

    # Conditional within-suffix distribution strictly for computing suffix center progression
    phi_cond = phi_true / np.maximum(phi_true.sum(axis=1, keepdims=True), 1e-6)
    char_axis = np.arange(U, dtype=np.float32)
    centers = (phi_cond * char_axis[None, :]).sum(axis=1)  # (T,)

    # 1. Character coverage using TRUE full-window normalized phi (NOT inflated by suffix renorm!)
    real_u = min(len(text), U - 1)
    if real_u > 0 and T > 0:
        char_peaks = phi_true[:, :real_u].max(axis=0)
        non_space_mask = np.array([ch != " " for ch in text[:real_u]], dtype=bool)
        if non_space_mask.any():
            char_coverage = float((char_peaks[non_space_mask] >= 0.14).mean())
            min_char_peak = float(char_peaks[non_space_mask].min())
        else:
            char_coverage, min_char_peak = 1.0, 1.0
    else:
        char_coverage, min_char_peak = 1.0, 1.0

    # 2. Monotonicity / stalls / jumps of attention center
    dc = np.diff(centers) if T > 1 else np.array([0.0])
    max_jump = float(dc.max()) if len(dc) else 0.0
    max_back = float((-dc).max()) if len(dc) else 0.0

    stall_cur = stall_max = 0
    for d in dc:
        if d < 0.03:
            stall_cur += 1
            if stall_cur > stall_max:
                stall_max = stall_cur
        else:
            stall_cur = 0

    # 3. Line-level & per-word geometry in model units (never double-rebase!)
    seq_geom = rebase_primed_offsets(seq_raw) if (was_primed and not already_rebased) else seq_raw
    abs_x = np.cumsum(seq_geom[:, 0]) if len(seq_geom) else np.zeros(1, dtype=np.float32)
    abs_y = np.cumsum(seq_geom[:, 1]) if len(seq_geom) else np.zeros(1, dtype=np.float32)
    span_x = float(abs_x.max() - abs_x.min()) if len(seq_geom) > 0 else 0.0
    h_p90 = float(np.percentile(abs_y, 95) - np.percentile(abs_y, 5)) if len(seq_geom) > 5 else 1.0
    w_pc = span_x / n_chars
    steps_pc = T / n_chars
    strokes_pc = n_strokes / n_chars

    # Baseline drift & left-to-right letter-height consistency
    if len(seq_geom) > 18:
        x_lo, x_hi = np.percentile(abs_x, 20), np.percentile(abs_x, 80)
        y_start = float(np.median(abs_y[abs_x <= x_lo]))
        y_end = float(np.median(abs_y[abs_x >= x_hi]))
        drift = abs(y_end - y_start) / max(1.0, h_p90)

        if span_x > 10.0:
            slope = (y_end - y_start) / max(1.0, float(x_hi - x_lo))
            y_det = abs_y - slope * (abs_x - abs_x.min())
        else:
            y_det = abs_y
        x_t1, x_t2 = np.percentile(abs_x, 33.3), np.percentile(abs_x, 66.7)
        seg_hs = []
        for seg_m in (abs_x <= x_t1, (abs_x > x_t1) & (abs_x <= x_t2), abs_x > x_t2):
            if seg_m.sum() >= 6:
                seg_hs.append(float(np.percentile(y_det[seg_m], 88) - np.percentile(y_det[seg_m], 12)))
        height_ratio = (min(seg_hs) / max(1.0, max(seg_hs))) if len(seg_hs) >= 2 else 1.0
        body_h_model = float(np.percentile(y_det, 88) - np.percentile(y_det, 12))
    else:
        drift = 0.0 if n_chars <= 8 else 9.9
        height_ratio = 1.0
        body_h_model = h_p90

    # Stray trailing stroke check (catches floating artifacts at the end of dates/lines)
    stray_tail_pen = 0.0
    if len(strokes) >= 3:
        prev_max_x = max(p[0] for s in strokes[:-1] for p in s)
        last_min_x = min(p[0] for p in strokes[-1])
        gap_last = last_min_x - prev_max_x
        thr_gap = max(125.0 if regime != "prose" else 110.0, 1.25 * w_pc)
        if gap_last > thr_gap:
            stray_tail_pen = (gap_last - thr_gap) * 0.14

    # 4. Regime-calibrated parameters (grounded in Astra's measured train stats!)
    if regime == "numeric":
        exp_word_w = 128.0
        spc_lo, spc_hi, spc_tgt, spc_w = 0.55, 1.65, 1.08, 2.5
        wpc_lo, wpc_hi = 75.0, 168.0
        gap_hi = 38.0
        steps_tgt = 16.5
        hr_floor = 0.65 if n_chars <= 12 else 0.70
        drift_thr = 0.50 if n_chars <= 12 else 0.40
        stall_thr = 34
    elif regime == "reference":
        exp_word_w = 118.0
        spc_lo, spc_hi, spc_tgt, spc_w = 0.58, 1.45, 0.96, 3.0
        wpc_lo, wpc_hi = 80.0, 150.0
        gap_hi = 32.0
        steps_tgt = 15.5
        hr_floor = 0.72
        drift_thr = 0.40
        stall_thr = 32
    else:  # prose
        exp_word_w = 108.0
        spc_lo, spc_hi, spc_tgt, spc_w = 0.64, 1.12, 0.80, 5.0
        wpc_lo, wpc_hi = 84.0, 130.0
        gap_hi = 24.0
        steps_tgt = 14.2
        hr_floor = 0.78 if n_chars >= 12 else 0.68
        drift_thr = 0.35 if n_chars >= 12 else 0.48
        stall_thr = 28

    # Per-word width stretch & compression using attention center alignment
    word_ratios = []
    word_spcs = []
    # Match lengths if rebase trimmed 1 leading step
    n_align = min(len(abs_x), len(centers), len(seq_geom))
    i = 0
    while i < real_u:
        if text[i] == " ":
            i += 1
            continue
        j = i
        while j < real_u and text[j] != " ":
            j += 1
        wlen = j - i
        if wlen >= 3 and n_align > 4:
            mask = (centers[:n_align] >= i - 0.25) & (centers[:n_align] <= j - 0.75)
            idxs = np.where(mask)[0]
            if len(idxs) >= 4:
                wx = abs_x[idxs]
                w_width = float(wx.max() - wx.min())
                expected_w = exp_word_w * wlen
                word_ratios.append(w_width / max(1.0, expected_w))
                word_spcs.append(float(seq_geom[idxs, 2].sum()) / wlen)
            else:
                word_ratios.append(0.1)
                word_spcs.append(0.0)
        i = j

    max_word_stretch = float(max(word_ratios)) if word_ratios else 1.0
    min_word_compress = float(min(word_ratios)) if word_ratios else 1.0
    min_word_spc = float(min(word_spcs)) if word_spcs else strokes_pc

    # Median horizontal inter-char gap in model units
    inter_char_gap = 25.0
    if len(strokes) >= 4:
        boxes = sorted((min(p[0] for p in s), max(p[0] for p in s)) for s in strokes)
        merged = [list(boxes[0])]
        for x0, x1 in boxes[1:]:
            if x0 <= merged[-1][1] + 2.5:
                merged[-1][1] = max(merged[-1][1], x1)
            else:
                merged.append([x0, x1])
        small_gaps = [
            merged[k + 1][0] - merged[k][1]
            for k in range(len(merged) - 1)
            if 4.0 <= (merged[k + 1][0] - merged[k][1]) <= 60.0
        ]
        if small_gaps:
            inter_char_gap = float(np.median(small_gaps))

    # Termination penalty: strongly prefer genuine pen-lift natural_end!
    if termination_reason == "natural_end":
        term_pen = 0.0
    elif termination_reason == "forced_end":
        term_pen = 30.0
    else:
        term_pen = 60.0

    # Prefix hang-up penalty (only meaningful when primed)
    suffix_mass_pen = max(0.0, 0.80 - mean_suffix_mass) * 35.0 if was_primed else 0.0

    # Composite geometric + attention health penalty (LOWER = BETTER)
    geo_penalty = (
        term_pen
        + suffix_mass_pen
        + max(0.0, 0.96 - char_coverage) * 42.0
        + max(0.0, stall_max - stall_thr) * 0.25
        + max(0.0, max_jump - 1.45) * 12.0
        + max(0.0, max_word_stretch - 1.40) * 14.0
        + max(0.0, 0.62 - min_word_compress) * 18.0
        + max(0.0, 0.45 - min_word_spc) * 16.0
        + max(0.0, spc_lo - strokes_pc) * 24.0
        + max(0.0, strokes_pc - spc_hi) * 12.0
        + abs(strokes_pc - spc_tgt) * spc_w
        + max(0.0, w_pc - wpc_hi) * 0.16
        + max(0.0, wpc_lo - w_pc) * 0.16
        + max(0.0, inter_char_gap - gap_hi) * 0.20
        + abs(steps_pc - steps_tgt) * 0.30
        + max(0.0, drift - drift_thr) * 4.0
        + max(0.0, hr_floor - height_ratio) * (24.0 if regime == "prose" else 14.0)
        + stray_tail_pen
    )

    out = {
        "completed": bool(termination_reason == "natural_end"),
        "done_any": bool(completed),
        "termination_reason": termination_reason,
        "regime": regime,
        "contains_price": bool(has_price),
        "steps": int(T),
        "strokes": int(n_strokes),
        "strokes_per_char": round(strokes_pc, 3),
        "steps_per_char": round(steps_pc, 2),
        "w_per_char": round(w_pc, 1),
        "inter_char_gap": round(inter_char_gap, 1),
        "span_x": round(span_x, 1),
        "body_h_model": round(body_h_model, 1),
        "height_ratio": round(height_ratio, 3),
        "drift": round(drift, 3),
        "char_coverage": round(char_coverage, 3),
        "min_char_peak": round(min_char_peak, 3),
        "mean_suffix_mass": round(mean_suffix_mass, 3),
        "start_suffix_mass": round(start_suffix_mass, 3),
        "max_stall_steps": int(stall_max),
        "max_jump_chars": round(max_jump, 2),
        "max_word_stretch": round(max_word_stretch, 2),
        "min_word_compress": round(min_word_compress, 2),
        "min_word_spc": round(min_word_spc, 2),
        "geo_penalty": round(float(geo_penalty), 3),
    }
    if mean_mdn_nll is not None:
        out["mean_mdn_nll"] = round(float(mean_mdn_nll), 4)
    if p95_mdn_nll is not None:
        out["p95_mdn_nll"] = round(float(p95_mdn_nll), 4)
    return out


def _unbiased_step_nll(
    pi_hat: torch.Tensor,
    sd_hat: torch.Tensor,
    mu_v: torch.Tensor,
    ro_v: torch.Tensor,
    eos_p: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    ef: torch.Tensor,
) -> torch.Tensor:
    """Compute exact unbiased MDN + Bernoulli EOS NLL of sampled step (B,) on GPU."""
    M = pi_hat.shape[-1]
    log_pi = F.log_softmax(pi_hat, dim=-1)  # (B, M)
    sd1 = torch.exp(sd_hat[:, :M]).clamp(min=1e-5)
    sd2 = torch.exp(sd_hat[:, M:]).clamp(min=1e-5)
    mu1 = mu_v[:, :M]
    mu2 = mu_v[:, M:]
    ro = ro_v.clamp(-0.995, 0.995)

    u1 = (dx.unsqueeze(-1) - mu1) / sd1
    u2 = (dy.unsqueeze(-1) - mu2) / sd2
    z = u1 * u1 + u2 * u2 - 2.0 * ro * u1 * u2
    one_m_ro2 = (1.0 - ro * ro).clamp(min=1e-6)

    log_norm = -math.log(2.0 * math.pi) - torch.log(sd1) - torch.log(sd2) - 0.5 * torch.log(one_m_ro2)
    log_mix = torch.logsumexp(log_pi + log_norm - z / (2.0 * one_m_ro2), dim=-1)
    ep = eos_p.clamp(1e-6, 1.0 - 1e-6)
    log_eos = ef * torch.log(ep) + (1.0 - ef) * torch.log(1.0 - ep)
    return -(log_mix + log_eos)


_PRIME_STATE_CACHE: Dict[tuple, tuple] = {}


def clear_prime_cache() -> None:
    """Explicitly clear cached primed RNN states (call after checkpoint/weight swaps)."""
    _PRIME_STATE_CACHE.clear()


def _hash_prime_payload(p_txt: str, prime_strokes: List[List[Tuple[float, float]]], prime_scale: float) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(p_txt.encode("utf-8"))
    h.update(f"|{prime_scale:.4f}|{len(prime_strokes)}|".encode("ascii"))
    for st in prime_strokes:
        arr = np.asarray(st, dtype=np.float32)
        h.update(arr.tobytes())
        h.update(b";")
    return h.hexdigest()


def _model_prime_weight_sig(m) -> tuple:
    """Fast full-layer checksum across all parameters used during prime warm-up + explicit rev counter."""
    rev = int(getattr(m, "_weight_rev", 0))
    sig_vals = []
    for mod in (m.lstm1, m.lstm2, m.lstm3, m.window):
        for p in mod.parameters():
            sig_vals.append(round(float(p.data.sum().item()), 6))
    return (rev, tuple(sig_vals))


def _get_cached_prime_state(
    synth: HandwritingSynthesizer,
    p_txt: str,
    prime_strokes: List[List[Tuple[float, float]]],
    prime_scale: float,
    device: torch.device,
):
    """
    Compute (or reuse cached) primed RNN states (x_last, w1, k1, h1, h2, h3) for `(p_txt + " ")`.
    Keys on a blake2b hash of the exact prime coordinates/text + full prime-path layer checksum
    so weight swaps or prime edits can NEVER hit stale cached states!
    """
    m = synth.model
    w_sig = _model_prime_weight_sig(m)
    p_hash = _hash_prime_payload(p_txt, prime_strokes, float(prime_scale))
    key = (id(m), str(device), p_hash, w_sig)
    cached = _PRIME_STATE_CACHE.get(key)
    if cached is not None:
        return cached

    mu_np = synth.mu.cpu().numpy()
    sd_np = synth.sd.cpu().numpy()
    c_p = synth._encode_text(p_txt + " ").to(device)  # (1, L_p + 1, A)

    sts = [[(p[0] * prime_scale, p[1] * prime_scale) for p in s] for s in prime_strokes if len(s) >= 2]
    offs = np.asarray(to_offsets(flatten_strokes(sts)), dtype=np.float32)
    offs[-1, 2] = 1.0
    norm = (offs - mu_np) / sd_np
    primed_x = torch.from_numpy(norm).unsqueeze(0).to(device)  # (1, T_p, 3)

    w1 = m.get_initial_window(1).to(device)
    k1 = torch.zeros(1, m.gaussian_components, device=device)
    h1_1, h2_1, h3_1 = m.get_all_initial_states(1)
    feed_x = torch.cat([torch.zeros(1, 1, 3, device=device), primed_x[:, :-1, :]], dim=1)

    o1_list = []
    w_list = []
    for pt in range(feed_x.shape[1]):
        xt_p = feed_x[:, pt : pt + 1, :]
        o1_p, h1_1 = m.lstm1(torch.cat([xt_p, w1], dim=-1), h1_1)
        phi_p, k1 = m.window(o1_p, c_p, k1)
        w1 = m.window.matmul_3d(phi_p, c_p)
        o1_list.append(o1_p)
        w_list.append(w1)

    O1_all = torch.cat(o1_list, dim=1)
    W_all = torch.cat(w_list, dim=1)
    O2_all, h2_1 = m.lstm2(torch.cat([feed_x, O1_all, W_all], dim=-1), h2_1)
    _, h3_1 = m.lstm3(torch.cat([feed_x, O2_all, W_all], dim=-1), h3_1)

    state = (primed_x[:, -1:, :].detach(), w1.detach(), k1.detach(), (h1_1[0].detach(), h1_1[1].detach()), (h2_1[0].detach(), h2_1[1].detach()), (h3_1[0].detach(), h3_1[1].detach()))
    if len(_PRIME_STATE_CACHE) >= 32:
        _PRIME_STATE_CACHE.pop(next(iter(_PRIME_STATE_CACHE)))
    _PRIME_STATE_CACHE[key] = state
    return state


@torch.no_grad()
def sample_batch_gpu(
    synth: HandwritingSynthesizer,
    text: str,
    device: torch.device,
    num_candidates: int = 12,
    bias: float = 1.15,
    pi_bias: Optional[Union[float, Sequence[float]]] = None,
    sd_bias: Optional[Union[float, Sequence[float]]] = None,
    multi_bias: bool = False,
    max_steps: int = 1350,
    seed: int = 42,
    prime_strokes: Optional[List[List[Tuple[float, float]]]] = None,
    prime_text: str = "",
    prime_scale: float = 7.5,
    include_raw: bool = False,
    forced_tail_cap: int = 45,
) -> List[Tuple[List[List[Tuple[float, float]]], Dict, np.ndarray]]:
    """
    Generate `num_candidates` independent trajectories for `text` IN PARALLEL on GPU!
    Supports scalar OR per-candidate vectorized `[B, 1]` `(pi_bias, sd_bias)` (or `multi_bias=True`
    for Astra's regime-aware multi-bias pool in a SINGLE GPU forward pass!).
    Does NOT mutate global torch/numpy RNG (uses a local torch.Generator).
    Returns list of (strokes_model_space, diagnostics_dict, phi_mat) sorted by geo_penalty ascending.
    When `include_raw=True`, attaches `diag["seq_raw"]` (rebased raw model-space offsets ready for RFT/CTC).
    """
    m = synth.model
    m.eval()

    B = int(num_candidates)
    clean_text = text.strip()
    regime = classify_text_regime(clean_text)
    has_price = text_contains_price(clean_text)

    if multi_bias and pi_bias is None and sd_bias is None:
        pb_vals, sb_vals = build_multi_bias_schedule(B, regime=regime, contains_price=has_price, center_bias=float(bias))
    else:
        pb_src = bias if pi_bias is None else pi_bias
        sb_src = bias if sd_bias is None else sd_bias
        if isinstance(pb_src, (list, tuple, np.ndarray, torch.Tensor)):
            pb_vals = [float(v) for v in pb_src]
            if len(pb_vals) != B:
                raise ValueError(f"pi_bias length {len(pb_vals)} != num_candidates {B}")
        else:
            pb_vals = [float(pb_src)] * B
        if isinstance(sb_src, (list, tuple, np.ndarray, torch.Tensor)):
            sb_vals = [float(v) for v in sb_src]
            if len(sb_vals) != B:
                raise ValueError(f"sd_bias length {len(sb_vals)} != num_candidates {B}")
        else:
            sb_vals = [float(sb_src)] * B

    pb = torch.tensor(pb_vals, device=device, dtype=torch.float32).reshape(B, 1)
    sb = torch.tensor(sb_vals, device=device, dtype=torch.float32).reshape(B, 1)

    mu_np = synth.mu.cpu().numpy()
    sd_np = synth.sd.cpu().numpy()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    use_prime = (prime_strokes is not None) and bool(prime_text.strip())
    if use_prime:
        p_txt = prime_text.strip()
        full_text = p_txt + " " + clean_text + " "
        prime_char_offset = len(p_txt) + 1
        c1 = synth._encode_text(full_text).to(device)  # (1, U_full, A)
        U_full = c1.shape[1]
        U_gen = U_full - prime_char_offset

        x_last, w1, k1, h1_1, h2_1, h3_1 = _get_cached_prime_state(
            synth, p_txt, prime_strokes, prime_scale, device
        )
        # Broadcast cached primed states (B=1 -> B) for instant vectorized parallel sampling!
        x = x_last.expand(B, -1, -1).contiguous()
        w = w1.expand(B, -1, -1).contiguous()
        k = k1.expand(B, -1).contiguous()
        h1 = (h1_1[0].expand(B, -1).contiguous(), h1_1[1].expand(B, -1).contiguous())
        h2 = (h2_1[0].expand(B, -1).contiguous(), h2_1[1].expand(B, -1).contiguous())
        h3 = (h3_1[0].expand(B, -1).contiguous(), h3_1[1].expand(B, -1).contiguous())
        c = c1.expand(B, -1, -1).contiguous()
    else:
        prime_char_offset = 0
        c1 = synth._encode_text(clean_text + " ").to(device)  # (1, U, A)
        U_full = c1.shape[1]
        U_gen = U_full
        c = c1.expand(B, -1, -1).contiguous()
        x = torch.zeros(B, 1, 3, device=device)
        w = m.get_initial_window(B).to(device)
        k = torch.zeros(B, m.gaussian_components, device=device)
        h1, h2, h3 = m.get_all_initial_states(B)

    # Dynamic step cap tailored to text length so 1 stalled candidate on a short prompt never wastes 1000 steps!
    eff_max_steps = min(int(max_steps), max(240, int(len(clean_text) * 28 + 140)))
    early_break_step = max(180, int(len(clean_text) * 24 + 80))

    M = m.mixture.num_components
    seq_buf = torch.zeros(B, eff_max_steps, 3, device=device)
    phi_buf = torch.zeros(B, eff_max_steps, U_gen, device=device)
    nll_buf = torch.zeros(B, eff_max_steps, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    # term_code: 0 = max_steps, 1 = natural_end, 2 = forced_end
    term_code = torch.zeros(B, dtype=torch.long, device=device)
    end_steps = torch.full((B,), eff_max_steps, dtype=torch.long, device=device)
    tail_steps = torch.zeros(B, dtype=torch.long, device=device)
    last_real_seen = torch.zeros(B, dtype=torch.bool, device=device)

    last_real_idx = max(prime_char_offset, U_full - 2)
    min_steps_before_end = max(4, int(len(clean_text) * 2.5))
    b_idx = torch.arange(B, device=device)
    last_executed_t = 0

    for t in range(eff_max_steps):
        last_executed_t = t
        xw = torch.cat([x, w], dim=-1)
        o1, h1 = m.lstm1(xw, h1)
        phi, k = m.window(o1, c, k)  # phi: (B, 1, U_full)
        w = m.window.matmul_3d(phi, c)

        # Compute LSTM2 + LSTM3 + mixture with decoupled pi_bias and sd_bias!
        in2 = torch.cat([x, o1, w], dim=-1)
        o2, h2 = m.lstm2(in2, h2)
        in3 = torch.cat([x, o2, w], dim=-1)
        o3, h3 = m.lstm3(in3, h3)
        h_cat = torch.cat([o1, o2, o3], dim=-1)  # (B, 1, 3H)

        pi_hat = m.mixture.pi(h_cat)[:, 0, :]  # (B, M)
        sd_hat = m.mixture.sd(h_cat)[:, 0, :]  # (B, 2M)
        mu_v = m.mixture.mu(h_cat)[:, 0, :]    # (B, 2M)
        ro_v = torch.tanh(m.mixture.ro(h_cat)[:, 0, :]).clamp(-0.995, 0.995)  # (B, M)
        eos_p = torch.sigmoid(m.mixture.eos(h_cat)[:, 0, 0])  # (B,)

        pi = F.softmax(pi_hat * (1.0 + pb), dim=-1)
        sd = torch.exp(sd_hat - sb)

        comp = torch.multinomial(pi, 1, generator=gen).squeeze(1)  # (B,)
        mux = mu_v[b_idx, comp]
        muy = mu_v[b_idx, comp + M]
        sdx = sd[b_idx, comp]
        sdy = sd[b_idx, comp + M]
        rho = ro_v[b_idx, comp]

        z1 = torch.randn(B, device=device, generator=gen)
        z2 = torch.randn(B, device=device, generator=gen)
        dx = mux + sdx * z1
        dy = muy + sdy * (rho * z1 + torch.sqrt((1.0 - rho * rho).clamp(min=1e-6)) * z2)

        u_rand = torch.rand(B, device=device, generator=gen)
        ef = (u_rand < eos_p).float()

        # Unbiased MDN self-NLL score (on GPU, virtually zero overhead)
        nll_buf[:, t] = _unbiased_step_nll(pi_hat, sd_hat, mu_v, ro_v, eos_p, dx, dy, ef)

        # Normalize phi over FULL window BEFORE slicing suffix (v9 Bug D fix!)
        phi_s = phi[:, 0, :]  # (B, U_full)
        phi_norm_full = phi_s / phi_s.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        phi_buf[:, t, :] = phi_norm_full[:, prime_char_offset:]

        # Repaired v9.1 stopping rule:
        # 1. Track whether attention has actually visited the final real character.
        # 2. If attention reaches the trailing space while pen is ALREADY up (prev_pen_up),
        #    stop BEFORE emitting a hallucinated stray trailing stroke (e.g., '|', '1', 'W' after '.').
        # 3. If pen is still DOWN finishing the final character, keep drawing until genuine pen-lift
        #    (ef > 0.5) up to forced_tail_cap=45 steps (never chops 20-35 pt final strokes!).
        argmax_u = phi_s.argmax(dim=-1)
        if t >= min_steps_before_end:
            # Strict last-real-char evidence: require attention peak >= 0.12 OR exact argmax == last_real_idx
            # (never fire if attention jumped directly onto the trailing space U_full - 1!)
            saw_last = (phi_norm_full[:, last_real_idx] >= 0.12) | (argmax_u == last_real_idx)
            last_real_seen = last_real_seen | saw_last

        at_end = (argmax_u == (U_full - 1)) | (phi_norm_full[:, U_full - 1] > 0.72)
        prev_pen_up = x[:, 0, 2] > 0.5
        clean_stop_before = (~done) & last_real_seen & at_end & prev_pen_up & (t > 0)

        tail_steps = torch.where(at_end & last_real_seen & (~clean_stop_before), tail_steps + 1, torch.zeros_like(tail_steps))

        natural_stop_after = (~done) & (~clean_stop_before) & last_real_seen & at_end & (ef > 0.5) & (tail_steps >= 1)
        forced_stop = (~done) & (~clean_stop_before) & (~natural_stop_after) & last_real_seen & (tail_steps >= int(forced_tail_cap))
        just_finished_after = natural_stop_after | forced_stop

        ef_out = torch.where(just_finished_after, torch.ones_like(ef), ef)
        xt = torch.stack([dx, dy, ef_out], dim=-1)  # (B, 3)
        seq_buf[:, t, :] = xt

        end_steps = torch.where(clean_stop_before, torch.full_like(end_steps, t), end_steps)
        end_steps = torch.where(just_finished_after, torch.full_like(end_steps, t + 1), end_steps)
        term_code = torch.where(clean_stop_before | natural_stop_after, torch.ones_like(term_code), term_code)
        term_code = torch.where(forced_stop, torch.full_like(term_code, 2), term_code)
        done = done | clean_stop_before | just_finished_after
        x = xt.unsqueeze(1)

        if (t & 7) == 7:
            done_cnt = int(done.sum().item())
            if done_cnt == B:
                break
            if t >= early_break_step and B >= 6 and done_cnt >= max(4, int(0.80 * B)):
                break

    # Bugfix 1: Clamp unfinished candidates' end_steps to actual executed steps (no unwritten trailing zeros!)
    end_steps = torch.where(done, end_steps, torch.full_like(end_steps, last_executed_t + 1))

    seq_cpu = seq_buf.cpu()
    phi_cpu = phi_buf.cpu().numpy()
    nll_cpu = nll_buf.cpu().numpy()
    end_cpu = end_steps.cpu().tolist()
    done_cpu = done.cpu().tolist()
    term_cpu = term_code.cpu().tolist()
    code_to_reason = {0: "max_steps", 1: "natural_end", 2: "forced_end"}

    results = []
    for b in range(B):
        T_b = int(end_cpu[b])
        seq_norm_b = seq_cpu[b, :T_b].numpy()
        seq_raw_b = seq_norm_b * sd_np + mu_np
        # Rebase primed trajectory AND trim matching leading rows of phi_b & nll_b (Bugfix 3!)
        if use_prime:
            seq_clean_b, n_trim = rebase_primed_offsets_with_trim(seq_raw_b)
            phi_b = phi_cpu[b, n_trim:T_b]
            nll_b = nll_cpu[b, n_trim:T_b]
        else:
            seq_clean_b = seq_raw_b
            phi_b = phi_cpu[b, :T_b]
            nll_b = nll_cpu[b, :T_b]
        if len(seq_clean_b) > 0:
            seq_clean_b[-1, 2] = 1.0
        mean_nll = float(nll_b.mean()) if len(nll_b) > 0 else 9.9
        p95_nll = float(np.percentile(nll_b, 95)) if len(nll_b) > 2 else mean_nll

        strokes_b = _offsets_to_strokes_keep_dots(seq_clean_b)
        reason_b = code_to_reason.get(int(term_cpu[b]), "max_steps")
        diag = analyze_candidate(
            clean_text,
            seq_clean_b,
            phi_b,
            strokes_b,
            bool(done_cpu[b]),
            termination_reason=reason_b,
            mean_mdn_nll=mean_nll,
            p95_mdn_nll=p95_nll,
            was_primed=use_prime,
            already_rebased=use_prime,
        )
        diag["cand_idx"] = b
        diag["pi_bias"] = round(float(pb_vals[b]), 3)
        diag["sd_bias"] = round(float(sb_vals[b]), 3)
        if include_raw:
            diag["seq_raw"] = seq_clean_b
        results.append((strokes_b, diag, phi_b))

    results.sort(key=lambda item: item[1]["geo_penalty"])
    return results
