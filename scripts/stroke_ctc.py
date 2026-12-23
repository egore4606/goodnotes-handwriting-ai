#!/usr/bin/env python3
"""
Lightweight Online Stroke-Trajectory BiGRU-CTC Reranker (~0.55M params, ~2.2 MB FP32, <30 MB VRAM).

Designed specifically for production Web UI HQ mode on Proxmox GTX 1050 Ti (4 GB VRAM):
  - Strictly trajectory-only 8-channel input features (ZERO image rendering, ZERO target leakage):
      [dx_n, dy_n, pen_up, rel_x, rel_y, speed, dir_x, dir_y]
  - Architecture (no aggressive temporal downsampling so repeated digits '00'/'11' & dots resolve cleanly):
      Conv1d(8->64, k=5) + BN + GELU -> Conv1d(64->96, k=5) + BN + GELU ->
      2-layer BiGRU(96 -> 128*2) -> LayerNorm -> Linear(256 -> vocab_size)
  - Batched GPU reranking of 10 HQ candidates in <40 ms on GTX 1050 Ti:
      score = 0.55 * norm_ctc_nll + 0.20 * greedy_cer + 0.15 * num_punct_mismatch + 0.10 * cal_geo
              + (10.0 if termination_reason != "natural_end" else 0.0)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_NUM_PUNCT_RE = re.compile(r"[0-9.,:;()/%-]")
_DIGIT_RE = re.compile(r"[0-9]")
_REPEAT_DIGIT_RE = re.compile(r"([0-9])\1+")
_PRICE_RE = re.compile(r"(?<!\d)(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2}(?!\d)")
_CRITICAL_CHARS = set("0123456789,()äöüÄÖÜß")


def _min_ctc_length(ids: List[int]) -> int:
    """Exact minimum number of CTC frames required to emit `ids` (including blanks between repeats)."""
    if not ids:
        return 0
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


def _repeat_digit_mismatch(tgt_digits: str, pred_digits: str) -> float:
    """Fraction of repeated-digit runs (e.g. '00', '11', '99') in target missing from prediction."""
    tgt_runs = [m.group(0) for m in _REPEAT_DIGIT_RE.finditer(tgt_digits)]
    if not tgt_runs:
        return 0.0
    pred_runs = [m.group(0) for m in _REPEAT_DIGIT_RE.finditer(pred_digits)]
    pred_pool = list(pred_runs)
    matched = 0
    for run in tgt_runs:
        if run in pred_pool:
            pred_pool.remove(run)
            matched += 1
    return 1.0 - (matched / len(tgt_runs))


def _critical_char_miss_rate(tgt: str, pred: str) -> float:
    """Multiset miss rate on high-impact glyphs (digits, commas, parens, German umlauts/ß)."""
    tgt_crit = [c for c in tgt if c in _CRITICAL_CHARS]
    if not tgt_crit:
        return 0.0
    pred_counts: Dict[str, int] = {}
    for c in pred:
        if c in _CRITICAL_CHARS:
            pred_counts[c] = pred_counts.get(c, 0) + 1
    matched = 0
    for c in tgt_crit:
        if pred_counts.get(c, 0) > 0:
            pred_counts[c] -= 1
            matched += 1
    return 1.0 - (matched / len(tgt_crit))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def offsets_to_ctc_features(seq_raw: np.ndarray) -> np.ndarray:
    """
    Convert raw rebased model-space (dx, dy, eos) offsets of shape (T, 3) into
    scale-invariant 8-channel trajectory features of shape (T, 8):
      [dx_n, dy_n, pen_up, rel_x, rel_y, speed, dir_x, dir_y].
    """
    arr = np.asarray(seq_raw, dtype=np.float32)
    T = len(arr)
    if T == 0:
        return np.zeros((1, 8), dtype=np.float32)

    dx = arr[:, 0].copy()
    dy = arr[:, 1].copy()
    dx[0] = 0.0
    dy[0] = 0.0
    pen_up = (arr[:, 2] > 0.5).astype(np.float32)

    abs_x = np.cumsum(dx)
    abs_y = np.cumsum(dy)

    if T >= 6:
        y_p90 = float(np.percentile(abs_y, 90))
        y_p10 = float(np.percentile(abs_y, 10))
        body_h = max(20.0, y_p90 - y_p10)
        y_med = float(np.median(abs_y))
    else:
        body_h = 100.0
        y_med = float(abs_y.mean())

    x_min = float(abs_x.min())
    x_span = max(body_h, float(abs_x.max() - x_min))

    dx_n = np.clip(dx / body_h, -4.0, 4.0)
    dy_n = np.clip(dy / body_h, -4.0, 4.0)
    rel_x = np.clip((abs_x - x_min) / x_span, 0.0, 1.0)
    rel_y = np.clip((abs_y - y_med) / max(10.0, 0.5 * body_h), -3.5, 3.5)

    step_mag = np.sqrt(dx * dx + dy * dy)
    speed = np.clip(step_mag / body_h, 0.0, 4.0)
    denom = np.maximum(step_mag, 1e-4)
    dir_x = np.where(step_mag > 1e-4, dx / denom, 0.0)
    dir_y = np.where(step_mag > 1e-4, dy / denom, 0.0)

    feats = np.stack([dx_n, dy_n, pen_up, rel_x, rel_y, speed, dir_x, dir_y], axis=-1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class StrokeCTCNet(nn.Module):
    """~0.55M-parameter Conv1d + 2xBiGRU online handwriting CTC recognizer."""

    def __init__(self, vocab_size: int, in_dim: int = 8, conv1: int = 64, conv2: int = 96, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.in_dim = int(in_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, conv1, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv1),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Conv1d(conv1, conv2, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv2),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        self.gru = nn.GRU(
            input_size=conv2,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, 8), lengths: (B,) int64 on CPU or device.
        Returns log_probs of shape (T, B, vocab_size) ready for F.ctc_loss.
        """
        # Mask padded positions before Conv1d
        B, T, _ = x.shape
        lens_dev = lengths.to(x.device)
        t_idx = torch.arange(T, device=x.device).unsqueeze(0)
        mask = (t_idx < lens_dev.unsqueeze(1)).unsqueeze(-1).to(x.dtype)

        h = (x * mask).transpose(1, 2)  # (B, 8, T)
        h = self.conv(h).transpose(1, 2) * mask  # (B, T, conv2)

        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=T)
        logits = self.head(self.drop(self.norm(out)))  # (B, T, V)
        return F.log_softmax(logits, dim=-1).transpose(0, 1)  # (T, B, V)


class StrokeCTCReranker:
    """Self-contained production wrapper for loading `checkpoints/ctc_reranker/best.pt` and reranking HQ candidates."""

    def __init__(self, model: StrokeCTCNet, charset: str, device: torch.device):
        self.model = model.to(device).eval()
        self.charset = str(charset)
        self.device = device
        # Blank is 0; chars are 1..len(charset)
        self.char_to_id = {ch: i + 1 for i, ch in enumerate(self.charset)}
        self.id_to_char = {i + 1: ch for i, ch in enumerate(self.charset)}

    @classmethod
    def load(cls, ckpt_path: str | Path, device: torch.device) -> "StrokeCTCReranker":
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        charset = str(ckpt["charset"])
        cfg = ckpt.get("config", {})
        net = StrokeCTCNet(
            vocab_size=len(charset) + 1,
            in_dim=int(cfg.get("in_dim", 8)),
            conv1=int(cfg.get("conv1", 64)),
            conv2=int(cfg.get("conv2", 96)),
            hidden=int(cfg.get("hidden", 128)),
            dropout=float(cfg.get("dropout", 0.15)),
        )
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, charset, device)

    def encode_text(self, text: str) -> List[int]:
        return [self.char_to_id[c] for c in text if c in self.char_to_id]

    def greedy_decode_ids(self, pred_ids: np.ndarray) -> str:
        chars: List[str] = []
        prev = 0
        for idx in pred_ids:
            v = int(idx)
            if v != 0 and v != prev:
                ch = self.id_to_char.get(v)
                if ch is not None:
                    chars.append(ch)
            prev = v
        return "".join(chars)

    @torch.no_grad()
    def score_batch(
        self,
        seq_raw_list: List[np.ndarray],
        target_text: str,
        diags: Optional[List[Dict]] = None,
        regime: Optional[str] = None,
    ) -> List[Dict]:
        """
        Score a batch of candidate trajectories for `target_text` in ONE GPU forward pass!
        v10 upgrades (Astra):
          - Uses `zero_infinity=False` + explicit `min_t` CTC alignment validity guard so
            impossible/truncated alignments NEVER receive a fake 0.0 CTC loss.
          - Explicitly handles unsupported target characters without distorting alignment.
          - Adds digit-only CER, repeated-digit ('00'/'11') mismatch, critical-glyph miss rate,
            and regime-specific scoring weights (`prose` vs `numeric`/`price` vs `reference`).
        """
        B = len(seq_raw_list)
        if B == 0:
            return []

        feats = [offsets_to_ctc_features(s) for s in seq_raw_list]
        lens = [len(f) for f in feats]
        max_t = max(lens)

        x_np = np.zeros((B, max_t, 8), dtype=np.float32)
        for i, f in enumerate(feats):
            x_np[i, : len(f)] = f

        x_t = torch.from_numpy(x_np).to(self.device)
        lens_t = torch.tensor(lens, dtype=torch.long)

        log_probs = self.model(x_t, lens_t)  # (T, B, V)
        pred_ids_all = log_probs.argmax(dim=-1).transpose(0, 1).cpu().numpy()  # (B, T)

        clean_tgt = target_text.strip()
        supported_chars = [c for c in clean_tgt if c in self.char_to_id]
        unsupported_cnt = len(clean_tgt) - len(supported_chars)
        clean_tgt_sup = "".join(supported_chars)
        tgt_ids = [self.char_to_id[c] for c in supported_chars]
        tgt_len = len(tgt_ids)
        min_t = _min_ctc_length(tgt_ids)

        tgt_np = "".join(_NUM_PUNCT_RE.findall(clean_tgt_sup))
        tgt_dig = "".join(_DIGIT_RE.findall(clean_tgt_sup))
        has_price_text = bool(_PRICE_RE.search(clean_tgt))

        # Compute exact CTC loss with zero_infinity=False ONLY on alignment-feasible candidates
        ctc_losses = np.full(B, np.inf, dtype=np.float32)
        if tgt_len > 0:
            valid_idxs = [i for i in range(B) if lens[i] >= min_t]
            if valid_idxs:
                sub_lp = log_probs[:, valid_idxs, :]
                sub_lens = torch.tensor([lens[i] for i in valid_idxs], dtype=torch.long, device=self.device)
                tgt_tensor = (
                    torch.tensor(tgt_ids, dtype=torch.long, device=self.device)
                    .unsqueeze(0)
                    .expand(len(valid_idxs), -1)
                    .contiguous()
                )
                tgt_lens = torch.full((len(valid_idxs),), tgt_len, dtype=torch.long, device=self.device)
                sub_losses = F.ctc_loss(
                    sub_lp,
                    tgt_tensor,
                    sub_lens,
                    tgt_lens,
                    blank=0,
                    reduction="none",
                    zero_infinity=False,
                ).cpu().numpy()
                for k, orig_i in enumerate(valid_idxs):
                    ctc_losses[orig_i] = float(sub_losses[k])
        else:
            ctc_losses = np.zeros(B, dtype=np.float32)

        results: List[Dict] = []
        for i in range(B):
            T_i = lens[i]
            d = diags[i] if (diags is not None and i < len(diags)) else {}
            greedy = self.greedy_decode_ids(pred_ids_all[i, :T_i]).strip()

            align_valid = (tgt_len == 0) or (T_i >= min_t and np.isfinite(ctc_losses[i]))
            if align_valid:
                norm_nll = float(ctc_losses[i]) / max(1, tgt_len)
                norm_nll = min(8.0, max(0.0, norm_nll))
                invalid_pen = 0.0
            else:
                norm_nll = 8.0
                invalid_pen = 20.0

            greedy_cer = _levenshtein(clean_tgt_sup, greedy) / max(1, len(clean_tgt_sup)) if clean_tgt_sup else 0.0
            if tgt_np:
                pred_np = "".join(_NUM_PUNCT_RE.findall(greedy))
                np_mis = _levenshtein(tgt_np, pred_np) / max(1, len(tgt_np))
            else:
                np_mis = 0.0

            if tgt_dig:
                pred_dig = "".join(_DIGIT_RE.findall(greedy))
                dig_cer = _levenshtein(tgt_dig, pred_dig) / max(1, len(tgt_dig))
                rep_dig_mis = _repeat_digit_mismatch(tgt_dig, pred_dig)
                dp_rate = 0.55 * dig_cer + 0.30 * np_mis + 0.15 * rep_dig_mis
            else:
                dig_cer = 0.0
                rep_dig_mis = 0.0
                dp_rate = np_mis

            crit_miss = _critical_char_miss_rate(clean_tgt_sup, greedy)

            geo_raw = float(d.get("geo_penalty", 0.0))
            term = str(d.get("termination_reason", "natural_end"))
            cal_geo = min(geo_raw, 40.0) / 10.0
            term_pen = 0.0 if term == "natural_end" else (8.0 if term == "forced_end" else 15.0)

            eff_regime = regime or str(d.get("regime", "prose"))
            is_price_or_num = (eff_regime in ("numeric", "price")) or bool(d.get("contains_price")) or has_price_text
            if is_price_or_num:
                w_nll, w_cer, w_dp, w_geo = 0.45, 0.15, 0.30, 0.10
            elif eff_regime in ("reference", "citation"):
                w_nll, w_cer, w_dp, w_geo = 0.50, 0.20, 0.20, 0.10
            else:
                w_nll, w_cer, w_dp, w_geo = 0.60, 0.25, 0.05, 0.10

            composite = (
                w_nll * norm_nll
                + w_cer * greedy_cer
                + w_dp * dp_rate
                + w_geo * cal_geo
                + 0.08 * crit_miss
                + term_pen
                + invalid_pen
            )
            results.append({
                "ctc_score": round(float(composite), 4),
                "norm_ctc_nll": round(float(norm_nll), 4),
                "greedy_cer": round(float(greedy_cer), 4),
                "digit_cer": round(float(dig_cer), 4),
                "repeat_digit_mismatch": round(float(rep_dig_mis), 4),
                "num_punct_mismatch": round(float(np_mis), 4),
                "crit_miss": round(float(crit_miss), 4),
                "ctc_align_valid": bool(align_valid),
                "unsupported_chars": int(unsupported_cnt),
                "greedy_text": greedy,
            })
        return results

    def rerank_candidates(
        self,
        cands: List[Tuple[list, Dict, np.ndarray]],
        target_text: str,
        regime: Optional[str] = None,
    ) -> List[Tuple[list, Dict, np.ndarray]]:
        """
        Rerank `sample_batch_gpu(..., include_raw=True)` candidates in-place by composite CTC score.
        Annotates each candidate's `diag` with `ctc_score`, `norm_ctc_nll`, `greedy_cer`, `greedy_text`, etc.
        """
        if not cands:
            return cands
        seq_list = [c[1]["seq_raw"] for c in cands]
        diags = [c[1] for c in cands]
        scores = self.score_batch(seq_list, target_text, diags=diags, regime=regime)
        for (_, d, _), sc in zip(cands, scores):
            d.update(sc)
        return sorted(cands, key=lambda item: item[1]["ctc_score"])
