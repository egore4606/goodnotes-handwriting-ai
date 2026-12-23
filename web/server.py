#!/usr/bin/env python3
"""
Local Web Studio Server for GoodNotes Handwriting AI.

Features:
  - Zero extra dependencies beyond Python stdlib + existing workspace .venv packages.
  - Auto-discovers checkpoints in checkpoints/ (prioritizing v9/v8_compact/v8_clean/v7).
  - True real-time Server-Sent Events (/api/generate-stream):
      * mode="live": streams strokes stroke-by-stroke as the RNN generates them,
        with Apple Pencil Catmull-Rom smoothing and end-of-line precision baseline lock.
      * mode="hq": runs fast GPU-batched best-of-N candidate selection (no Qwen needed,
        <0.5 GB VRAM) and streams each precision-locked line smoothly.
      * --mock: zero-GPU synthetic calligraphy mode for instant UI/API testing.
  - Native GoodNotes 6 .goodnotes export (/api/export/goodnotes) via inkbridge +
    data/templates/goodnotes_a4_wide_ruled.pdf.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.cookies
import http.server
import json
import math
import mimetypes
import os
import random
import re
import secrets
import socketserver
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
STATIC_ASSETS: Dict[str, Tuple[Path, str]] = {
    "app.js": (STATIC_DIR / "app.js", "application/javascript; charset=utf-8"),
    "style.css": (STATIC_DIR / "style.css", "text/css; charset=utf-8"),
    "index.html": (STATIC_DIR / "index.html", "text/html; charset=utf-8"),
    "login.html": (STATIC_DIR / "login.html", "text/html; charset=utf-8"),
}
CHECKPOINTS_DIR = ROOT / "checkpoints"
TEMPLATE_PDF_PATH = ROOT / "data" / "templates" / "goodnotes_a4_wide_ruled.pdf"

# Keep all caches/temp inside workspace
os.environ.setdefault("TEMP", str(ROOT / ".tmp"))
os.environ.setdefault("TMP", str(ROOT / ".tmp"))
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("PYTHONPYCACHEPREFIX", str(ROOT / ".cache" / "pycache"))

# Add workspace libraries to sys.path
for extra_path in (
    ROOT / "external" / "pytorch-hst",
    ROOT / "external" / "inkbridge" / "src",
    ROOT / "scripts",
):
    p_str = str(extra_path)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

# Exact GoodNotes 6 A4 Wide-Ruled geometry (matching scripts/goodnotes_a4_export.py)
GN_A4_W = 1091.35
GN_A4_H = 1543.47
GN_FIRST_RULED_Y = 91.20833
GN_LINE_SPACING = 45.83333
GN_NUM_LINES = 31
GN_PAPER_RGB = (0.972549, 0.96862745, 0.9137255)
USER_INK_RGBA = (0.118, 0.106, 0.106, 1.0)
USER_PEN_WIDTH = 3.35


# ---------------------------------------------------------------------------
# Geometry, Smoothing & Precision Baseline Locking (self-contained, zero Qwen)
# ---------------------------------------------------------------------------

def _catmull_rom_segment(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    n_samples: int,
    alpha: float = 0.5,
) -> List[np.ndarray]:
    def tj(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
        d = float(np.linalg.norm(pb - pa))
        return ti + max(1e-4, d) ** alpha

    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)

    ts = np.linspace(t1, t2, max(2, n_samples), endpoint=False)
    out = []
    for t in ts:
        A1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1
        A2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2
        A3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3
        B1 = ((t2 - t) / (t2 - t0)) * A1 + ((t - t0) / (t2 - t0)) * A2
        B2 = ((t3 - t) / (t3 - t1)) * A2 + ((t - t1) / (t3 - t1)) * A3
        C = ((t2 - t) / (t2 - t1)) * B1 + ((t - t1) / (t2 - t1)) * B2
        out.append(C)
    return out


def smooth_apple_pencil_stroke(
    pts_in: List[Tuple[float, float]],
    corner_cos_thresh: float = -0.35,
    laplacian_passes: int = 3,
    laplacian_weight: float = 0.25,
    target_step_px: float = 2.6,
) -> List[Tuple[float, float]]:
    """Corner-preserving Apple Pencil curve smoother matching goodnotes_a4_export.py."""
    if len(pts_in) <= 2:
        return list(pts_in)

    pts: List[np.ndarray] = [np.array(pts_in[0], dtype=np.float64)]
    for x, y in pts_in[1:-1]:
        p = np.array([x, y], dtype=np.float64)
        if np.linalg.norm(p - pts[-1]) >= 0.45:
            pts.append(p)
    p_end = np.array(pts_in[-1], dtype=np.float64)
    if np.linalg.norm(p_end - pts[-1]) >= 0.20 or len(pts) == 1:
        pts.append(p_end)

    if len(pts) <= 3:
        return [(float(p[0]), float(p[1])) for p in pts]

    arr = np.vstack(pts)
    bbox_max = max(float(arr[:, 0].max() - arr[:, 0].min()), float(arr[:, 1].max() - arr[:, 1].min()))
    if bbox_max < 6.5:
        return [(float(p[0]), float(p[1])) for p in pts]

    corner_idxs = [0]
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - pts[i - 1]
        v2 = pts[i + 1] - pts[i]
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 > 1e-4 and l2 > 1e-4:
            cos_a = float(np.dot(v1, v2) / (l1 * l2))
            if cos_a < corner_cos_thresh:
                corner_idxs.append(i)
    corner_idxs.append(len(pts) - 1)

    result: List[Tuple[float, float]] = []
    for seg_i in range(len(corner_idxs) - 1):
        i0, i1 = corner_idxs[seg_i], corner_idxs[seg_i + 1]
        chain = [pts[k].copy() for k in range(i0, i1 + 1)]

        if len(chain) >= 4:
            w = laplacian_weight
            for _ in range(laplacian_passes):
                nxt = [chain[0]]
                for k in range(1, len(chain) - 1):
                    nxt.append(w * chain[k - 1] + (1.0 - 2.0 * w) * chain[k] + w * chain[k + 1])
                nxt.append(chain[-1])
                chain = nxt

        if len(chain) >= 3:
            p_pre = 2.0 * chain[0] - chain[1]
            p_post = 2.0 * chain[-1] - chain[-2]
            ext = [p_pre] + chain + [p_post]
            dense: List[np.ndarray] = []
            for k in range(1, len(ext) - 2):
                seg_len = float(np.linalg.norm(ext[k + 1] - ext[k]))
                n_sub = max(2, min(14, int(math.ceil(seg_len / target_step_px))))
                dense.extend(_catmull_rom_segment(ext[k - 1], ext[k], ext[k + 1], ext[k + 2], n_sub, alpha=0.5))
            dense.append(chain[-1])
        else:
            dense = chain

        for idx_d, p in enumerate(dense):
            if seg_i > 0 and idx_d == 0:
                continue
            result.append((float(p[0]), float(p[1])))

    return result


def lock_line_precision_baseline(
    strokes_canvas: List[List[Tuple[float, float]]],
    target_ruled_y: float,
    baseline_above_rule_px: float = 4.3,
    bin_width_px: float = 28.0,
    sigma_x: float = 82.0,
    max_slope: float = 0.08,
    human_micro_wave_px: float = 0.15,
    rng: Optional[random.Random] = None,
) -> List[List[Tuple[float, float]]]:
    """Precision 28px-bin slope-clamped baseline lock matching goodnotes_a4_v8_export.py."""
    if not strokes_canvas:
        return strokes_canvas

    body_pts = []
    for st in strokes_canvas:
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        h = max(ys) - min(ys)
        w = max(xs) - min(xs)
        if h < 6.5 and w < 8.0:
            continue
        if h < 4.0 and w > 10.0:
            continue
        body_pts.extend(st)

    all_x = [p[0] for st in strokes_canvas for p in st]
    all_y = [p[1] for st in strokes_canvas for p in st]
    x_min, x_max = min(all_x), max(all_x)

    if len(body_pts) < 12 or (x_max - x_min) < 40.0:
        dy = (target_ruled_y - baseline_above_rule_px) - float(np.percentile(all_y, 76))
        return [[(x, y + dy) for x, y in st] for st in strokes_canvas]

    bx = np.array([p[0] for p in body_pts], dtype=np.float64)
    by = np.array([p[1] for p in body_pts], dtype=np.float64)

    n_bins = max(3, int(round((x_max - x_min) / bin_width_px)))
    edges = np.linspace(x_min, x_max + 1e-3, n_bins + 1)
    anchors_x, anchors_y = [], []
    for i in range(n_bins):
        mask = (bx >= edges[i]) & (bx < edges[i + 1])
        if mask.sum() >= 3:
            ys_bin = by[mask]
            anchors_x.append(float(0.5 * (edges[i] + edges[i + 1])))
            anchors_y.append(float(np.percentile(ys_bin, 76)))

    if len(anchors_x) < 3:
        dy = (target_ruled_y - baseline_above_rule_px) - float(np.percentile(by, 76))
        return [[(x, y + dy) for x, y in st] for st in strokes_canvas]

    ax = np.array(anchors_x, dtype=np.float64)
    ay = np.array(anchors_y, dtype=np.float64)

    def eval_kernel(xq: np.ndarray, weights: np.ndarray) -> np.ndarray:
        out = np.empty_like(xq, dtype=np.float64)
        inv2s2 = 1.0 / (2.0 * sigma_x * sigma_x)
        for idx, xv in enumerate(xq):
            w = weights * np.exp(-((ax - xv) ** 2) * inv2s2)
            ws = float(w.sum())
            out[idx] = float((w * ay).sum() / ws) if ws > 1e-8 else float(np.median(ay))
        return out

    est0 = eval_kernel(ax, np.ones_like(ay))
    resid = ay - est0
    mad = max(2.2, float(np.median(np.abs(resid))) * 1.4826)
    w1 = np.where(
        (resid >= -1.4 * mad) & (resid <= 1.1 * mad),
        1.0,
        np.where(
            resid > 1.1 * mad,
            (1.1 * mad / np.maximum(resid, 1e-4)) ** 2.5,
            (1.4 * mad / np.maximum(-resid, 1e-4)) ** 2,
        ),
    )

    grid_x = np.linspace(x_min - 4.0, x_max + 4.0, 96)
    grid_base = eval_kernel(grid_x, w1)

    dx_g = float(grid_x[1] - grid_x[0])
    max_dy = max_slope * dx_g
    mid = len(grid_base) // 2
    clamped = grid_base.copy()
    for i in range(mid + 1, len(clamped)):
        clamped[i] = float(np.clip(clamped[i], clamped[i - 1] - max_dy, clamped[i - 1] + max_dy))
    for i in range(mid - 1, -1, -1):
        clamped[i] = float(np.clip(clamped[i], clamped[i + 1] - max_dy, clamped[i + 1] + max_dy))

    phase = rng.uniform(0.0, 2.0 * math.pi) if rng else 0.0
    target_y = target_ruled_y - baseline_above_rule_px

    locked = []
    for st in strokes_canvas:
        new_st = []
        for x, y in st:
            local_base = float(np.interp(x, grid_x, clamped))
            micro = human_micro_wave_px * math.sin((x - x_min) / 190.0 + phase)
            new_st.append((x, y - local_base + target_y + micro))
        locked.append(new_st)
    return locked


def split_line_balanced(text: str, max_chunk_chars: int = 38) -> List[str]:
    """Split lines > max_chunk_chars at a clean word boundary near the middle."""
    s = text.strip()
    if len(s) <= max_chunk_chars:
        return [s]
    words = s.split()
    if len(words) < 3:
        return [s]
    mid = len(s) / 2.0
    best_i = 1
    best_diff = 1e9
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        diff = abs(len(left) - mid)
        if diff < best_diff:
            best_diff = diff
            best_i = i
    left_s = " ".join(words[:best_i])
    right_s = " ".join(words[best_i:])
    res: List[str] = []
    for part in (left_s, right_s):
        if len(part) > max_chunk_chars + 12 and len(part.split()) >= 3:
            res.extend(split_line_balanced(part, max_chunk_chars))
        else:
            res.append(part)
    return res


def compute_uniform_line_inv_scale(
    body_h_model: float,
    text: str,
    base_model_scale: float = 5.55,
    target_body_h_px: float = 23.5,
) -> float:
    base_inv = (target_body_h_px / 24.0) / base_model_scale
    if body_h_model < 35.0:
        return base_inv
    raw_inv = target_body_h_px / body_h_model
    if len(text.strip()) < 18:
        raw_inv = 0.55 * base_inv + 0.45 * raw_inv
    lo = (target_body_h_px / 24.0) / 7.4
    hi = (target_body_h_px / 24.0) / 4.2
    return float(min(hi, max(lo, raw_inv)))


def round_pts(pts: List[Tuple[float, float]]) -> List[List[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]


def wrap_document_lines(
    text: str,
    title: str = "",
    date: str = "",
    include_header: bool = False,
    compactness: float = 0.90,
    line_height: float = 23.5,
    max_pages: int = 12,
) -> Tuple[List[Dict[str, Any]], bool, int]:
    """
    Convert user text + optional header/date into multi-page A4 line slots (31 lines/page).
    Returns (tasks, truncated, total_pages).
    Each task: {"page_index": int, "slot_k": int, "text": str, "align": "left"|"right", "is_header": bool}
    """
    tasks: List[Dict[str, Any]] = []
    page_idx = 0
    slot_k = 0
    truncated = False

    def advance_slot(step: int = 1) -> bool:
        nonlocal page_idx, slot_k, truncated
        slot_k += step
        while slot_k >= GN_NUM_LINES:
            slot_k -= GN_NUM_LINES
            page_idx += 1
        if page_idx >= max_pages:
            truncated = True
            return False
        return True

    if include_header and (title.strip() or date.strip()):
        if title.strip():
            tasks.append({"page_index": 0, "slot_k": 0, "text": title.strip(), "align": "left", "is_header": True})
        if date.strip():
            tasks.append({"page_index": 0, "slot_k": 0, "text": date.strip(), "align": "right", "is_header": True})
        slot_k = 2  # Leave one clean blank line below header on page 1

    est_px_per_char = 18.8 * compactness * (line_height / 23.5)
    avail_w = 1042.0
    max_chars = max(28, min(72, int(avail_w / max(10.0, est_px_per_char))))

    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for raw in raw_lines:
        if truncated:
            break
        stripped = raw.strip()
        if not stripped:
            # Skip redundant blank line right at the very top of a fresh page
            if slot_k > 0:
                advance_slot(1)
            continue

        words = stripped.split()
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if cur and len(cand) > max_chars:
                if page_idx >= max_pages:
                    truncated = True
                    break
                tasks.append({"page_index": page_idx, "slot_k": slot_k, "text": cur, "align": "left", "is_header": False})
                if not advance_slot(1):
                    cur = ""
                    break
                cur = w
            else:
                cur = cand
        if cur and not truncated:
            if page_idx >= max_pages:
                truncated = True
            else:
                tasks.append({"page_index": page_idx, "slot_k": slot_k, "text": cur, "align": "left", "is_header": False})
                advance_slot(1)

    total_pages = (max(int(t["page_index"]) for t in tasks) + 1) if tasks else 1
    return tasks, truncated, total_pages


# ---------------------------------------------------------------------------
# Checkpoint Auto-Discovery & Lazy Model Manager
# ---------------------------------------------------------------------------

def _checkpoint_priority(rel_id: str) -> Tuple[int, int, str]:
    """Lower tuple sorts first: v10 paired-benchmark winners first, proven v8_compact fallback."""
    low = rel_id.lower()
    if "v10_compact" in low and "best_ema" in low:
        return (0, 0, low)
    if "v10_clean" in low and "best_raw" in low:
        return (1, 0, low)
    if "v10_compact" in low and "best_raw" in low:
        return (2, 0, low)
    if "v8_compact" in low and "best_raw" in low:
        return (3, 0, low)
    if "v8_clean" in low and "best_raw" in low:
        return (4, 0, low)
    if "v10_clean" in low and "best_ema" in low:
        return (5, 0, low)
    if "v9_pro" in low and "best_ema" in low:
        return (6, 0, low)
    m = re.search(r"v(\d+)", low)
    ver = int(m.group(1)) if m else 0
    is_best = 0 if "best" in low else 1
    return (20 - ver, is_best, low)


def discover_checkpoints() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Scan checkpoints/ for valid model dirs (model.pt + meta.json), skipping intermediate epochs."""
    if not CHECKPOINTS_DIR.exists():
        return [], None

    found: List[Dict[str, Any]] = []
    for model_pt in CHECKPOINTS_DIR.rglob("model.pt"):
        ckpt_dir = model_pt.parent
        meta_json = ckpt_dir / "meta.json"
        if not meta_json.exists():
            continue
        rel = ckpt_dir.relative_to(CHECKPOINTS_DIR).as_posix()
        # Skip intermediate epoch_* folders to keep UI clean
        if any(part.lower().startswith("epoch_") for part in ckpt_dir.relative_to(CHECKPOINTS_DIR).parts):
            continue
        parts = rel.split("/")
        group = parts[0]
        label = rel.replace("/", " / ")
        found.append({
            "id": rel,
            "label": label,
            "group": group,
            "path": str(ckpt_dir),
            "is_default": False,
        })

    found.sort(key=lambda c: _checkpoint_priority(c["id"]))
    default_id = found[0]["id"] if found else None
    if found:
        found[0]["is_default"] = True
    return found, default_id


class ModelManager:
    """Thread-safe lazy loader & single-model cache (zero VRAM used in --mock mode)."""

    def __init__(self, device_pref: str = "auto", mock_mode: bool = False):
        self.device_pref = device_pref
        self.mock_mode = mock_mode
        self._lock = threading.Lock()
        self._loaded_id: Optional[str] = None
        self._synth: Any = None
        self._device: Any = None
        self._ctc_reranker: Any = None
        self._ctc_checked: bool = False

    def get_ctc_reranker(self, device: Any) -> Any:
        """Lazily load lightweight 2 MB online BiGRU-CTC reranker if checkpoints/ctc_reranker/best.pt exists."""
        if self.mock_mode or device is None:
            return None
        with self._lock:
            if self._ctc_checked:
                return self._ctc_reranker
            self._ctc_checked = True
            ctc_path = CHECKPOINTS_DIR / "ctc_reranker" / "best.pt"
            if not ctc_path.exists():
                return None
            try:
                from stroke_ctc import StrokeCTCReranker
                t0 = time.time()
                self._ctc_reranker = StrokeCTCReranker.load(ctc_path, device)
                print(f"[WebUI] Loaded 2 MB StrokeCTCReranker on {device} in {time.time() - t0:.2f}s", flush=True)
            except Exception as exc:
                print(f"[WebUI] Warning: could not load StrokeCTCReranker: {exc}", flush=True)
                self._ctc_reranker = None
            return self._ctc_reranker

    @property
    def loaded_checkpoint(self) -> Optional[str]:
        return self._loaded_id

    def device_label(self) -> str:
        if self.mock_mode:
            return "mock (CPU, 0 VRAM)"
        if self._device is not None:
            return str(self._device)
        return f"auto ({self.device_pref})"

    def get_model(self, ckpt_id: Optional[str], bias: float = 1.18):
        """Return (synth, device, resolved_ckpt_id). Caller should hold generation lock."""
        if self.mock_mode:
            return None, None, ckpt_id or "mock_v8_demo"

        ckpts, default_id = discover_checkpoints()
        by_id = {c["id"]: c for c in ckpts}
        target_id = ckpt_id if (ckpt_id and ckpt_id in by_id) else default_id
        if not target_id or target_id not in by_id:
            raise RuntimeError("Не найдено ни одного чекпоинта в папке checkpoints/.")

        with self._lock:
            if self._synth is not None and self._loaded_id == target_id:
                return self._synth, self._device, target_id

            import torch
            from handwriting_synthesis.sampling import HandwritingSynthesizer

            if self.device_pref == "cpu":
                dev = torch.device("cpu")
            elif self.device_pref == "cuda":
                dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            else:
                dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            # Unload previous checkpoint cleanly and invalidate cached prime states
            if self._synth is not None:
                try:
                    from fast_batch_sampler import clear_prime_cache
                    clear_prime_cache()
                except Exception:
                    pass
                del self._synth
                self._synth = None
                self._loaded_id = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ckpt_path = by_id[target_id]["path"]
            print(f"[WebUI] Loading checkpoint '{target_id}' on {dev}...", flush=True)
            t0 = time.time()
            synth = HandwritingSynthesizer.load(ckpt_path, dev, bias=bias)
            synth.model.eval()
            print(f"[WebUI] Loaded '{target_id}' in {time.time() - t0:.2f}s", flush=True)

            self._synth = synth
            self._device = dev
            self._loaded_id = target_id
            return synth, dev, target_id


# ---------------------------------------------------------------------------
# Streaming Generators: Mock, Live Step-by-Step RNN, and HQ Best-of-N
# ---------------------------------------------------------------------------

def _sanitize_for_charset_with_report(text: str, synth: Any) -> Tuple[str, List[str]]:
    """
    Unicode NFC normalize + transparently substitute/report unsupported characters so
    symbols like '€' are never silently deleted without telling the user!
    """
    norm_text = unicodedata.normalize("NFC", text or "")
    if synth is None or not hasattr(synth, "tokenizer"):
        return norm_text.strip() or " ", []
    charset = set(synth.tokenizer.charset)
    replacements = {
        "—": "-",
        "–": "-",
        "−": "-",
        "„": '"',
        "“": '"',
        "”": '"',
        "‚": "'",
        "‘": "'",
        "’": "'",
        "…": "...",
        "×": "x",
        "÷": "/",
        "\u00a0": " ",
        "\t": " ",
    }
    out: List[str] = []
    warnings: List[str] = []
    dropped: List[str] = []
    saw_euro = False

    for ch in norm_text:
        if ch == "€" and "€" not in charset:
            saw_euro = True
            if out and out[-1] != " ":
                out.append(" ")
            out.extend("EUR")
            continue
        ch_r = replacements.get(ch, ch)
        for c in ch_r:
            if c in charset:
                out.append(c)
            elif not c.isspace():
                if c not in dropped:
                    dropped.append(c)

    if saw_euro:
        warnings.append("Символ «€» заменён на «EUR» (нет в алфавите модели)")
    if dropped:
        shown = "".join(dropped[:6])
        warnings.append(f"Символы вне алфавита пропущены: {shown}")

    cleaned = re.sub(r" {2,}", " ", "".join(out)).strip()
    return (cleaned if cleaned else " "), warnings


def _sanitize_for_charset(text: str, synth: Any) -> str:
    """Replace unsupported characters cleanly so tokenizer never crashes."""
    cleaned, _ = _sanitize_for_charset_with_report(text, synth)
    return cleaned


def _generate_mock_line_strokes(
    text: str,
    slot_k: int,
    align: str,
    compactness: float,
    line_height: float,
    rng: random.Random,
) -> List[List[Tuple[float, float]]]:
    """Generate realistic cursive-like synthetic strokes for --mock mode (0 VRAM)."""
    ruled_y = GN_FIRST_RULED_Y + GN_LINE_SPACING * slot_k
    base_y = ruled_y - 4.3
    char_w = 16.5 * compactness * (line_height / 23.5)
    body_h = line_height * 0.56
    asc_h = line_height * 0.98
    desc_h = line_height * 0.45

    words = text.split()
    total_est_w = max(40.0, len(text) * char_w)
    if align == "right":
        cursor_x = max(50.0, 1070.0 - total_est_w)
    else:
        cursor_x = 18.0 + rng.uniform(-2.0, 3.0)

    ascenders = set("bdfhkltÄÖÜABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    descenders = set("gjpqyf")
    dotted = set("ijäöü")

    strokes: List[List[Tuple[float, float]]] = []
    for wi, word in enumerate(words):
        if wi > 0:
            cursor_x += char_w * rng.uniform(0.85, 1.15)
        if cursor_x > 1060.0:
            break

        pts: List[Tuple[float, float]] = []
        dots: List[Tuple[float, float]] = []
        for ci, ch in enumerate(word):
            if cursor_x > 1068.0:
                break
            w_c = char_w * (0.55 if ch in "il1.,:;!'" else rng.uniform(0.86, 1.12))
            is_asc = ch in ascenders
            is_desc = ch in descenders
            top_y = base_y - (asc_h if is_asc else body_h) + rng.uniform(-1.2, 1.2)
            bot_y = base_y + (desc_h if is_desc else 0.0) + rng.uniform(-0.8, 0.8)
            slant = rng.uniform(1.5, 3.2)

            # Build a flowing cursive letter loop
            n_sub = 9
            phase = rng.uniform(0.0, math.pi * 0.4)
            for k in range(n_sub):
                u = k / float(n_sub - 1)
                x = cursor_x + u * w_c + slant * (1.0 - math.sin(u * math.pi))
                wave = math.sin(u * math.pi * 2.0 + phase)
                if is_asc:
                    y = base_y - body_h * 0.5 - (asc_h - body_h * 0.5) * math.sin(u * math.pi) + wave * 2.5
                elif is_desc:
                    y = base_y - body_h * 0.4 + desc_h * math.sin(u * math.pi) * (1.0 if u > 0.35 else -0.5)
                else:
                    y = base_y - body_h * (0.5 + 0.46 * math.sin(u * math.pi * 2.0 - 0.5))
                y = max(top_y - 2.0, min(bot_y + 2.0, y))
                pts.append((x, y))

            if ch in dotted:
                if ch in "äöü":
                    dots.append((cursor_x + w_c * 0.32, base_y - body_h - 6.5))
                    dots.append((cursor_x + w_c * 0.72, base_y - body_h - 6.5))
                else:
                    dots.append((cursor_x + w_c * 0.52, base_y - body_h - 6.8))

            cursor_x += w_c

            # Natural pen-lift every 2-4 letters like real handwriting
            if len(pts) >= 16 and (ci == len(word) - 1 or rng.random() < 0.38):
                strokes.append(smooth_apple_pencil_stroke(pts))
                pts = []

        if len(pts) >= 2:
            strokes.append(smooth_apple_pencil_stroke(pts))
        for dx, dy in dots:
            strokes.append([(dx, dy), (dx + 1.8, dy + 0.8)])

    return strokes


_PRIMES_CACHE: Optional[Dict[str, Tuple[list, str]]] = None


def _get_local_style_primes() -> Dict[str, Tuple[list, str]]:
    """Load optional local 4-family style primes (de, en, numeric, reference) from checkpoints/style_primes.json."""
    global _PRIMES_CACHE
    if _PRIMES_CACHE is not None:
        return _PRIMES_CACHE
    _PRIMES_CACHE = {}
    compact_p = CHECKPOINTS_DIR / "style_primes.json"
    if compact_p.exists():
        try:
            with open(compact_p, encoding="utf-8") as f:
                raw = json.load(f)
            for key in ("de", "en", "numeric", "reference"):
                item = raw.get(key)
                if isinstance(item, dict) and item.get("strokes") and item.get("text"):
                    _PRIMES_CACHE[key] = (item["strokes"], str(item["text"]))
        except Exception:
            _PRIMES_CACHE = {}
    return _PRIMES_CACHE


_DE_STOPWORDS = (
    " der ", " die ", " das ", " und ", " ein ", " eine ", " mit ", " ist ", " für ", " nicht ",
    " auch ", " auf ", " von ", " zu ", " den ", " dem ", " des ", " vgl.", " bzw.", " uhr",
)
_EN_STOPWORDS = (
    " the ", " and ", " with ", " that ", " this ", " for ", " are ", " have ", " from ", " which ",
)


def _detect_document_language(full_text: str) -> str:
    """Detect dominant language across the whole document so short citations/numbers keep context."""
    s = full_text or ""
    if any(c in s for c in "äöüÄÖÜß"):
        return "de"
    low = f" {s.lower()} "
    de_hits = sum(low.count(tok) for tok in _DE_STOPWORDS)
    en_hits = sum(low.count(tok) for tok in _EN_STOPWORDS)
    return "en" if en_hits > de_hits else "de"


def _pick_prime_for_text(
    text: str,
    enable_prime: bool = True,
    doc_lang: str = "de",
    prime_family: str = "auto",
) -> Tuple[Optional[list], str]:
    """
    Route line text to the best of 4 prime families (de, en, numeric, reference),
    or honor an explicit user override ('auto' | 'de' | 'en' | 'numeric' | 'reference' | 'none').
    """
    pf = (prime_family or "auto").strip().lower()
    if (not enable_prime) or pf == "none":
        return None, ""
    s = text.strip()
    if len(s) < 2:
        return None, ""
    primes = _get_local_style_primes()
    if not primes:
        return None, ""

    if pf in ("de", "en", "numeric", "reference") and pf in primes:
        return primes[pf]

    from fast_batch_sampler import classify_text_regime
    regime = classify_text_regime(s)

    if regime == "numeric":
        for k in ("numeric", doc_lang, "de"):
            if k in primes:
                return primes[k]
    elif regime == "reference":
        for k in ("reference", doc_lang, "de"):
            if k in primes:
                return primes[k]

    low = f" {s.lower()} "
    line_de = any(c in s for c in "äöüÄÖÜß") or any(tok in low for tok in _DE_STOPWORDS)
    line_en = any(tok in low for tok in _EN_STOPWORDS)
    if line_de and not line_en:
        key = "de"
    elif line_en and not line_de:
        key = "en"
    else:
        key = doc_lang if doc_lang in ("de", "en") else "de"

    if key in primes:
        return primes[key]
    return next(iter(primes.values()))


def _stream_rnn_chunk_live(
    synth: Any,
    text: str,
    device: Any,
    *,
    bias: float,
    seed: int,
    max_steps: int = 1350,
    prime_strokes: Optional[list] = None,
    prime_text: str = "",
    prime_scale: float = 7.5,
) -> Generator[Tuple[str, Any], None, None]:
    """
    Step-by-step PyTorch RNN generator that yields:
      ("stroke", stroke_pts_model) as each pen stroke finishes,
      ("done", (all_strokes_model, body_h_model, completed)) at chunk end.
    Optionally primes hidden states on a compact neat exemplar (~0.04s) for dramatically cleaner letters.
    """
    import torch
    import torch.nn.functional as F
    from handwriting_synthesis.data import flatten_strokes, to_offsets

    m = synth.model
    m.eval()
    clean_text = _sanitize_for_charset(text, synth)
    mu_np = synth.mu.cpu().numpy()
    sd_np = synth.sd.cpu().numpy()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    M = m.mixture.num_components
    use_prime = (prime_strokes is not None) and bool(prime_text.strip())

    cur_x = 0.0
    cur_y = 0.0
    cur_stroke: List[Tuple[float, float]] = []
    all_strokes: List[List[Tuple[float, float]]] = []
    all_abs_x: List[float] = []
    all_abs_y: List[float] = []
    tail_steps = 0
    completed = False

    with torch.no_grad():
        if use_prime:
            from fast_batch_sampler import _get_cached_prime_state
            p_clean = _sanitize_for_charset(prime_text, synth)
            prime_char_offset = len(p_clean) + 1
            c = synth._encode_text(p_clean + " " + clean_text + " ").to(device)
            U = c.shape[1]
            x, w, k, h1_c, h2_c, h3_c = _get_cached_prime_state(
                synth, p_clean, prime_strokes, prime_scale, device
            )
            h1 = (h1_c[0].clone(), h1_c[1].clone())
            h2 = (h2_c[0].clone(), h2_c[1].clone())
            h3 = (h3_c[0].clone(), h3_c[1].clone())
        else:
            prime_char_offset = 0
            c = synth._encode_text(clean_text + " ").to(device)
            U = c.shape[1]
            x = torch.zeros(1, 1, 3, device=device)
            w = m.get_initial_window(1).to(device)
            k = torch.zeros(1, m.gaussian_components, device=device)
            h1, h2, h3 = m.get_all_initial_states(1)

        eff_max_steps = min(int(max_steps), max(240, int(len(clean_text) * 28 + 140)))
        last_real_idx = max(prime_char_offset, U - 2)
        min_steps_before_end = max(4, int(len(clean_text) * 2.5))
        last_real_seen = False

        for _t in range(eff_max_steps):
            xw = torch.cat([x, w], dim=-1)
            o1, h1 = m.lstm1(xw, h1)
            phi, k = m.window(o1, c, k)
            w = m.window.matmul_3d(phi, c)

            in2 = torch.cat([x, o1, w], dim=-1)
            o2, h2 = m.lstm2(in2, h2)
            in3 = torch.cat([x, o2, w], dim=-1)
            o3, h3 = m.lstm3(in3, h3)
            h_cat = torch.cat([o1, o2, o3], dim=-1)

            pi_hat = m.mixture.pi(h_cat)[0, 0, :]
            sd_hat = m.mixture.sd(h_cat)[0, 0, :]
            mu_v = m.mixture.mu(h_cat)[0, 0, :]
            ro_v = torch.tanh(m.mixture.ro(h_cat)[0, 0, :]).clamp(-0.995, 0.995)
            eos_p = torch.sigmoid(m.mixture.eos(h_cat)[0, 0, 0])

            pi = F.softmax(pi_hat * (1.0 + bias), dim=-1)
            sd = torch.exp(sd_hat - bias)

            comp = int(torch.multinomial(pi, 1, generator=gen).item())
            mux = mu_v[comp]
            muy = mu_v[comp + M]
            sdx = sd[comp]
            sdy = sd[comp + M]
            rho = ro_v[comp]

            z1 = torch.randn((), device=device, generator=gen)
            z2 = torch.randn((), device=device, generator=gen)
            dx_n = mux + sdx * z1
            dy_n = muy + sdy * (rho * z1 + torch.sqrt((1.0 - rho * rho).clamp(min=1e-6)) * z2)
            ef_val = 1.0 if float(torch.rand((), device=device, generator=gen).item()) < float(eos_p.item()) else 0.0

            phi_s = phi[0, 0, :]
            phi_norm = phi_s / phi_s.sum().clamp(min=1e-6)
            argmax_u = int(phi_s.argmax().item())
            if _t >= min_steps_before_end and (float(phi_norm[last_real_idx].item()) >= 0.12 or argmax_u == last_real_idx):
                last_real_seen = True
            at_end = (argmax_u == (U - 1)) or (float(phi_norm[U - 1].item()) > 0.72)
            prev_pen_up = float(x[0, 0, 2].item()) > 0.5
            if last_real_seen and at_end and prev_pen_up and _t > 0:
                completed = True
                break
            tail_steps = (tail_steps + 1) if (at_end and last_real_seen) else 0
            natural_stop = last_real_seen and at_end and (ef_val > 0.5) and (tail_steps >= 1)
            forced_stop = (not natural_stop) and last_real_seen and (tail_steps >= 45)
            just_finished = natural_stop or forced_stop
            ef_out = 1.0 if just_finished else ef_val

            ef_t = torch.tensor(ef_out, device=device, dtype=dx_n.dtype)
            x = torch.stack([dx_n, dy_n, ef_t]).view(1, 1, 3)

            # Unnormalize offset -> absolute model coords (rebase step 0 when primed!)
            if use_prime and _t == 0:
                if ef_out > 0.5:
                    if just_finished:
                        completed = True
                        break
                    continue
                raw_dx, raw_dy = 0.0, 0.0
            else:
                raw_dx = float(dx_n.item()) * float(sd_np[0]) + float(mu_np[0])
                raw_dy = float(dy_n.item()) * float(sd_np[1]) + float(mu_np[1])
            cur_x += raw_dx
            cur_y += raw_dy
            all_abs_x.append(cur_x)
            all_abs_y.append(cur_y)
            cur_stroke.append((cur_x, cur_y))

            if ef_out > 0.5:
                if len(cur_stroke) == 1:
                    x0, y0 = cur_stroke[0]
                    st_out = [(x0, y0), (x0 + 2.5, y0 + 1.0)]
                else:
                    st_out = cur_stroke
                if len(st_out) >= 2:
                    all_strokes.append(st_out)
                    yield ("stroke", st_out)
                cur_stroke = []

            if just_finished:
                completed = True
                break

    if len(cur_stroke) >= 2:
        all_strokes.append(cur_stroke)
        yield ("stroke", cur_stroke)

    # Estimate body height in model space
    body_h_model = 132.0
    if len(all_abs_y) > 12:
        ax_arr = np.array(all_abs_x, dtype=np.float64)
        ay_arr = np.array(all_abs_y, dtype=np.float64)
        span = float(ax_arr.max() - ax_arr.min())
        if span > 10.0:
            x_lo, x_hi = np.percentile(ax_arr, 20), np.percentile(ax_arr, 80)
            y_s = float(np.median(ay_arr[ax_arr <= x_lo]))
            y_e = float(np.median(ay_arr[ax_arr >= x_hi]))
            slope = (y_e - y_s) / max(1.0, float(x_hi - x_lo))
            y_det = ay_arr - slope * (ax_arr - ax_arr.min())
        else:
            y_det = ay_arr
        body_h_model = float(np.percentile(y_det, 88) - np.percentile(y_det, 12))

    yield ("done", (all_strokes, body_h_model, completed))


def _generate_hq_line(
    synth: Any,
    device: Any,
    ctc_reranker: Any,
    line_text: str,
    slot_k: int,
    align: str,
    *,
    bias: float,
    compactness: float,
    line_height: float,
    num_cands: int,
    multi_bias: bool,
    seed: int,
    p_st: Optional[list],
    p_tx: str,
    rng: random.Random,
) -> Tuple[List[List[Tuple[float, float]]], Dict[str, Any]]:
    """Generate a single HQ Best-of-N + BiGRU-CTC precision-locked A4 line (shared by SSE & single-line regen)."""
    from fast_batch_sampler import classify_text_regime, sample_batch_gpu, text_contains_price

    ruled_y = GN_FIRST_RULED_Y + GN_LINE_SPACING * slot_k
    chunks = split_line_balanced(line_text, max_chunk_chars=38)
    left_margin = 16.5 + rng.uniform(-2.0, 3.0)
    word_gap_px = 15.5 * compactness

    stitched: List[List[Tuple[float, float]]] = []
    cur_x_ref = 0.0
    penalties: List[float] = []
    ctc_scores: List[float] = []
    used_cands = num_cands

    for ci, ch_txt in enumerate(chunks):
        clean_ch = _sanitize_for_charset(ch_txt, synth)
        reg = classify_text_regime(clean_ch)
        is_hard = (reg in ("numeric", "reference")) or text_contains_price(clean_ch)
        eff_cands = max(num_cands, 16) if (is_hard and num_cands >= 10) else num_cands
        used_cands = max(used_cands, eff_cands)

        cands = sample_batch_gpu(
            synth,
            clean_ch,
            device,
            num_candidates=eff_cands,
            bias=bias,
            multi_bias=multi_bias,
            max_steps=1350,
            seed=seed + ci * 1013,
            prime_strokes=p_st,
            prime_text=p_tx,
            include_raw=(ctc_reranker is not None),
        )
        if ctc_reranker is not None:
            cands = ctc_reranker.rerank_candidates(cands, clean_ch)
            ctc_scores.append(float(cands[0][1].get("ctc_score", 0.0)))
        best_st, best_diag, _ = cands[0]
        penalties.append(float(best_diag.get("geo_penalty", 0.0)))
        if not best_st:
            continue
        inv_y = compute_uniform_line_inv_scale(
            float(best_diag.get("body_h_model", 132.0)),
            clean_ch,
            5.55,
            line_height,
        )
        inv_x = inv_y * compactness
        min_x = min(p[0] for s in best_st for p in s)
        cv = [[(cur_x_ref + (px - min_x) * inv_x, py * inv_y) for px, py in s] for s in best_st]
        locked = lock_line_precision_baseline(cv, 0.0, baseline_above_rule_px=0.0, human_micro_wave_px=0.0)
        stitched.extend(locked)
        cur_x_ref = max(p[0] for s in locked for p in s) + word_gap_px

    final_strokes = _place_and_smooth_line(stitched, ruled_y, align, left_margin, rng)
    metrics: Dict[str, Any] = {
        "strokes": len(final_strokes),
        "chunks": len(chunks),
        "num_cands": used_cands,
        "multi_bias": bool(multi_bias),
        "geo_penalty": round(float(np.mean(penalties)) if penalties else 0.0, 2),
        "ctc_reranked": bool(ctc_reranker is not None),
    }
    if ctc_scores:
        metrics["ctc_score"] = round(float(np.mean(ctc_scores)), 3)
    return final_strokes, metrics


def regenerate_single_line(manager: ModelManager, params: Dict[str, Any]) -> Dict[str, Any]:
    """Regenerate ONE clicked line on the A4 canvas cleanly with a fresh seed in ~0.5-1.0s."""
    t0 = time.time()
    line_text = str(params.get("text", "") or "").strip()
    if not line_text:
        raise ValueError("Пустой текст строки для перегенерации.")
    page_index = max(0, int(params.get("page_index", 0)))
    slot_k = max(0, min(GN_NUM_LINES - 1, int(params.get("slot_k", 0))))
    align = str(params.get("align", "left"))
    if align not in ("left", "right"):
        align = "left"

    checkpoint = params.get("checkpoint") or None
    bias = max(0.5, min(2.0, float(params.get("bias", 1.18))))
    compactness = max(0.65, min(1.35, float(params.get("compactness", 0.90))))
    line_height = max(16.0, min(32.0, float(params.get("line_height", 23.5))))
    seed = int(params.get("seed", random.randint(1, 999999)))
    num_cands = max(4, min(20, int(params.get("num_cands", 12))))
    multi_bias = bool(params.get("multi_bias", True))
    prime_family = str(params.get("prime_family", "auto"))
    doc_lang = str(params.get("doc_lang", _detect_document_language(line_text)))
    force_mock = bool(params.get("mock", False)) or manager.mock_mode
    rng = random.Random(seed)

    if force_mock:
        mock_st = _generate_mock_line_strokes(line_text, slot_k, align, compactness, line_height, rng)
        return {
            "ok": True,
            "page_index": page_index,
            "slot_k": slot_k,
            "align": align,
            "text": line_text,
            "seed": seed,
            "strokes": [round_pts(s) for s in mock_st],
            "metrics": {"strokes": len(mock_st), "mock": True, "elapsed_sec": round(time.time() - t0, 2)},
        }

    synth, device, resolved_ckpt = manager.get_model(checkpoint, bias=bias)
    ctc_reranker = manager.get_ctc_reranker(device)
    p_st, p_tx = _pick_prime_for_text(line_text, enable_prime=True, doc_lang=doc_lang, prime_family=prime_family)
    final_strokes, metrics = _generate_hq_line(
        synth,
        device,
        ctc_reranker,
        line_text,
        slot_k,
        align,
        bias=bias,
        compactness=compactness,
        line_height=line_height,
        num_cands=num_cands,
        multi_bias=multi_bias,
        seed=seed,
        p_st=p_st,
        p_tx=p_tx,
        rng=rng,
    )
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    metrics["checkpoint"] = resolved_ckpt
    return {
        "ok": True,
        "page_index": page_index,
        "slot_k": slot_k,
        "align": align,
        "text": line_text,
        "seed": seed,
        "strokes": [round_pts(s) for s in final_strokes],
        "metrics": metrics,
    }


def generate_stream_events(
    manager: ModelManager,
    params: Dict[str, Any],
) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
    """Main SSE event generator supporting multi-page mock, live, and multi-bias CTC HQ modes."""
    t_start = time.time()
    text = str(params.get("text", "") or "")
    title = str(params.get("title", "") or "")
    date = str(params.get("date", "") or "")
    include_header = bool(params.get("include_header", False))
    checkpoint = params.get("checkpoint") or None
    mode = str(params.get("mode", "live")).lower()
    if mode not in ("live", "hq"):
        mode = "live"

    bias = max(0.5, min(2.0, float(params.get("bias", 1.18))))
    compactness = max(0.65, min(1.35, float(params.get("compactness", 0.90))))
    line_height = max(16.0, min(32.0, float(params.get("line_height", 23.5))))
    seed = int(params.get("seed", 2026))
    num_cands = max(4, min(20, int(params.get("num_cands", 12))))
    multi_bias = bool(params.get("multi_bias", True))
    prime_family = str(params.get("prime_family", "auto"))
    force_mock = bool(params.get("mock", False)) or manager.mock_mode

    tasks, truncated, total_pages = wrap_document_lines(
        text=text,
        title=title,
        date=date,
        include_header=include_header,
        compactness=compactness,
        line_height=line_height,
    )

    if not tasks:
        yield ("error", {"message": "Введите текст для генерации."})
        return

    synth = None
    device = None
    resolved_ckpt = checkpoint or "mock_v8_demo"
    if not force_mock:
        try:
            synth, device, resolved_ckpt = manager.get_model(checkpoint, bias=bias)
        except Exception as exc:
            yield ("error", {"message": f"Ошибка загрузки модели: {exc}"})
            return

    doc_lang = _detect_document_language(f"{title}\n{text}")
    warnings: List[str] = []
    if not force_mock and synth is not None:
        for task in tasks:
            _, w_list = _sanitize_for_charset_with_report(str(task["text"]), synth)
            for w_msg in w_list:
                if w_msg not in warnings:
                    warnings.append(w_msg)

    yield ("start", {
        "total_lines": len(tasks),
        "total_pages": total_pages,
        "mode": mode,
        "checkpoint": resolved_ckpt,
        "seed": seed,
        "doc_lang": doc_lang,
        "mock": force_mock,
        "truncated": truncated,
        "warnings": warnings,
    })

    rng = random.Random(seed)
    total_strokes = 0

    for line_idx, task in enumerate(tasks):
        page_index = int(task["page_index"])
        slot_k = int(task["slot_k"])
        line_text = str(task["text"])
        align = str(task["align"])
        ruled_y = GN_FIRST_RULED_Y + GN_LINE_SPACING * slot_k

        yield ("line_start", {
            "line_index": line_idx,
            "page_index": page_index,
            "total_lines": len(tasks),
            "total_pages": total_pages,
            "slot_k": slot_k,
            "align": align,
            "text": line_text,
        })

        # ---- MOCK MODE (0 VRAM, realistic smooth live streaming) ----
        if force_mock:
            mock_strokes = _generate_mock_line_strokes(
                line_text, slot_k, align, compactness, line_height, rng
            )
            if mode == "live":
                for st_i, st in enumerate(mock_strokes):
                    total_strokes += 1
                    yield ("stroke", {
                        "line_index": line_idx,
                        "page_index": page_index,
                        "slot_k": slot_k,
                        "stroke_index": st_i,
                        "points": round_pts(st),
                    })
                    time.sleep(0.012)
                yield ("line_refined", {
                    "line_index": line_idx,
                    "page_index": page_index,
                    "slot_k": slot_k,
                    "align": align,
                    "text": line_text,
                    "strokes": [round_pts(s) for s in mock_strokes],
                    "metrics": {"strokes": len(mock_strokes), "mock": True},
                })
            else:
                time.sleep(0.05)
                total_strokes += len(mock_strokes)
                yield ("line", {
                    "line_index": line_idx,
                    "page_index": page_index,
                    "slot_k": slot_k,
                    "align": align,
                    "text": line_text,
                    "strokes": [round_pts(s) for s in mock_strokes],
                    "metrics": {"strokes": len(mock_strokes), "mock": True},
                })
            continue

        # ---- REAL MODEL: LIVE MODE (stroke-by-stroke streaming!) ----
        chunks = split_line_balanced(line_text, max_chunk_chars=38)
        left_margin = 16.5 + rng.uniform(-2.0, 3.0)
        word_gap_px = 15.5 * compactness
        use_prime_flag = bool(params.get("style_prime", True))
        p_st, p_tx = _pick_prime_for_text(
            line_text, enable_prime=use_prime_flag, doc_lang=doc_lang, prime_family=prime_family
        )

        if mode == "live":
            est_inv_y = (line_height / 24.0) / 5.55
            est_inv_x = est_inv_y * compactness
            cursor_x = left_margin if align == "left" else max(420.0, 1068.0 - len(line_text) * 16.5 * compactness)

            chunk_results: List[Tuple[List[List[Tuple[float, float]]], float]] = []
            live_stroke_counter = 0

            for ci, ch_txt in enumerate(chunks):
                ch_min_x: Optional[float] = None
                ch_y_ref: Optional[float] = None
                ch_max_x_live = cursor_x

                for ev_kind, payload in _stream_rnn_chunk_live(
                    synth,
                    ch_txt,
                    device,
                    bias=bias,
                    seed=seed + line_idx * 97 + ci * 1013,
                    prime_strokes=p_st,
                    prime_text=p_tx,
                ):
                    if ev_kind == "stroke":
                        st_m: List[Tuple[float, float]] = payload
                        if ch_min_x is None:
                            ch_min_x = min(p[0] for p in st_m)
                        if ch_y_ref is None:
                            ch_y_ref = float(np.percentile([p[1] for p in st_m], 76))
                        live_cv = [
                            (
                                cursor_x + (px - ch_min_x) * est_inv_x,
                                (ruled_y - 4.3) + (py - ch_y_ref) * est_inv_y,
                            )
                            for px, py in st_m
                        ]
                        sm_live = smooth_apple_pencil_stroke(live_cv)
                        if len(sm_live) >= 2:
                            ch_max_x_live = max(ch_max_x_live, max(p[0] for p in sm_live))
                            yield ("stroke", {
                                "line_index": line_idx,
                                "page_index": page_index,
                                "slot_k": slot_k,
                                "stroke_index": live_stroke_counter,
                                "points": round_pts(sm_live),
                            })
                            live_stroke_counter += 1
                    elif ev_kind == "done":
                        all_st_m, body_h_m, _completed = payload
                        chunk_results.append((all_st_m, body_h_m))
                        cursor_x = ch_max_x_live + word_gap_px

            # End-of-line precision baseline lock & margin fit
            stitched: List[List[Tuple[float, float]]] = []
            cur_x_ref = 0.0
            for ci, (st_m, bh_m) in enumerate(chunk_results):
                if not st_m:
                    continue
                inv_y = compute_uniform_line_inv_scale(bh_m, chunks[ci], 5.55, line_height)
                inv_x = inv_y * compactness
                min_x = min(p[0] for s in st_m for p in s)
                cv = [[(cur_x_ref + (px - min_x) * inv_x, py * inv_y) for px, py in s] for s in st_m]
                locked = lock_line_precision_baseline(cv, 0.0, baseline_above_rule_px=0.0, human_micro_wave_px=0.0)
                stitched.extend(locked)
                cur_x_ref = max(p[0] for s in locked for p in s) + word_gap_px

            final_strokes = _place_and_smooth_line(stitched, ruled_y, align, left_margin, rng)
            total_strokes += len(final_strokes)
            yield ("line_refined", {
                "line_index": line_idx,
                "page_index": page_index,
                "slot_k": slot_k,
                "align": align,
                "text": line_text,
                "strokes": [round_pts(s) for s in final_strokes],
                "metrics": {"strokes": len(final_strokes), "chunks": len(chunks)},
            })

        # ---- REAL MODEL: HQ BEST-OF-N MODE (multi-bias GPU batch + 2 MB StrokeCTCReranker) ----
        else:
            ctc_reranker = manager.get_ctc_reranker(device)
            final_strokes, line_metrics = _generate_hq_line(
                synth,
                device,
                ctc_reranker,
                line_text,
                slot_k,
                align,
                bias=bias,
                compactness=compactness,
                line_height=line_height,
                num_cands=num_cands,
                multi_bias=multi_bias,
                seed=seed + line_idx * 97,
                p_st=p_st,
                p_tx=p_tx,
                rng=rng,
            )
            total_strokes += len(final_strokes)
            yield ("line", {
                "line_index": line_idx,
                "page_index": page_index,
                "slot_k": slot_k,
                "align": align,
                "text": line_text,
                "strokes": [round_pts(s) for s in final_strokes],
                "metrics": line_metrics,
            })

    yield ("done", {
        "total_lines": len(tasks),
        "total_pages": total_pages,
        "total_strokes": total_strokes,
        "elapsed_sec": round(time.time() - t_start, 2),
        "truncated": truncated,
    })


def _place_and_smooth_line(
    stitched: List[List[Tuple[float, float]]],
    ruled_y: float,
    align: str,
    left_margin: float,
    rng: random.Random,
) -> List[List[Tuple[float, float]]]:
    """Place a y=0 baseline-locked line onto ruled_y with margin fit + Apple Pencil smoother."""
    if not stitched:
        return []
    ax = [p[0] for s in stitched for p in s]
    min_x, max_x = min(ax), max(ax)
    span_x = max(1.0, max_x - min_x)
    right_edge = 1074.0
    avail_w = right_edge - left_margin
    fit = min(1.0, avail_w / span_x)

    if align == "right":
        x_origin = max(left_margin, right_edge - span_x * fit)
    else:
        x_origin = left_margin

    target_y = ruled_y - 4.3
    phase = rng.uniform(0.0, 2.0 * math.pi)
    placed = [
        [
            (
                x_origin + (px - min_x) * fit,
                target_y + py * fit + 0.15 * math.sin((px - min_x) / 190.0 + phase),
            )
            for px, py in s
        ]
        for s in stitched
    ]
    smoothed = [smooth_apple_pencil_stroke(s) for s in placed]
    return [s for s in smoothed if len(s) >= 2]


# ---------------------------------------------------------------------------
# GoodNotes 6 Binary Export Helper
# ---------------------------------------------------------------------------

def _hex_to_rgba(hex_color: str) -> Tuple[float, float, float, float]:
    s = hex_color.strip().lstrip("#")
    if len(s) == 6:
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            return (r, g, b, 1.0)
        except ValueError:
            pass
    return USER_INK_RGBA


def build_goodnotes_bytes(payload: Dict[str, Any]) -> bytes:
    """Pack single-page OR multi-page frontend strokes into a verified native GoodNotes 6 .goodnotes archive."""
    from inkbridge.formats.goodnotes import write_goodnotes
    from inkbridge.ir import NoteDocument, NotePage, PdfBackground, Stroke, StrokePoint

    title = str(payload.get("title") or "Handwriting AI — A4 Page").strip()
    default_width = float(payload.get("pen_width", USER_PEN_WIDTH))
    default_rgba = _hex_to_rgba(str(payload.get("ink_color", "#1E1B1B")))

    def _parse_strokes(raw_list: list) -> List[Stroke]:
        out: List[Stroke] = []
        for item in raw_list:
            if isinstance(item, dict):
                raw_pts = item.get("points", [])
                w = float(item.get("width", default_width))
                rgba = tuple(float(v) for v in item["rgba"]) if "rgba" in item else default_rgba
            else:
                raw_pts = item
                w = default_width
                rgba = default_rgba
            if len(raw_pts) < 2:
                continue
            pts = [StrokePoint(x=float(p[0]), y=float(p[1]), pressure=0.75) for p in raw_pts]
            out.append(Stroke(points=pts, width=w, rgba=rgba, pen_type="ballpoint"))
        return out

    pdf_attachments = {}
    pdf_bg = None
    if TEMPLATE_PDF_PATH.exists():
        pdf_attachments["a4_wide_ruled"] = TEMPLATE_PDF_PATH.read_bytes()
        pdf_bg = PdfBackground(pdf_id="a4_wide_ruled", page_index=0)

    raw_pages = payload.get("pages")
    if isinstance(raw_pages, list) and len(raw_pages) > 0:
        page_stroke_lists = [
            _parse_strokes(p.get("strokes", []) if isinstance(p, dict) else p)
            for p in raw_pages
        ]
    else:
        page_stroke_lists = [_parse_strokes(payload.get("strokes", []))]

    note_pages = [
        NotePage(
            page_number=idx + 1,
            width=GN_A4_W,
            height=GN_A4_H,
            bg_rgb=GN_PAPER_RGB,
            strokes=st_list,
            pdf_bg=pdf_bg,
        )
        for idx, st_list in enumerate(page_stroke_lists)
    ]
    doc = NoteDocument(title=title, pages=note_pages, pdf_attachments=pdf_attachments)

    tmp_dir = ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".goodnotes", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        write_goodnotes(doc, tmp_path)
        return tmp_path.read_bytes()
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Authentication & Session Security (PBKDF2-SHA256 + Signed HttpOnly Cookie)
# ---------------------------------------------------------------------------

def hash_password_pbkdf2(password: str, iterations: int = 200_000) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${dk.hex()}"


def verify_password_pbkdf2(password: str, encoded: str) -> bool:
    try:
        scheme, it_s, salt_hex, dk_hex = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(it_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


class AuthManager:
    COOKIE_NAME = "hw_session"
    SESSION_TTL_SEC = 7 * 24 * 3600  # 7 days
    MAX_FAILS = 5
    LOCK_WINDOW_SEC = 10 * 60        # 10 minutes

    def __init__(
        self,
        username: Optional[str] = None,
        password_hash: Optional[str] = None,
        password_plain: Optional[str] = None,
        secret: Optional[str] = None,
    ):
        self.username = (username or "").strip()
        if password_hash:
            self.password_hash = password_hash.strip()
        elif password_plain:
            self.password_hash = hash_password_pbkdf2(password_plain)
        else:
            self.password_hash = ""
        self.enabled = bool(self.username and self.password_hash)

        if secret and secret.strip():
            self._secret = secret.strip().encode("utf-8")
        else:
            sec_path = ROOT / ".tmp" / ".auth_secret"
            sec_path.parent.mkdir(parents=True, exist_ok=True)
            if sec_path.exists():
                self._secret = sec_path.read_bytes().strip()
            else:
                self._secret = secrets.token_hex(32).encode("utf-8")
                sec_path.write_bytes(self._secret)
                try:
                    os.chmod(sec_path, 0o600)
                except OSError:
                    pass

        self._lock = threading.Lock()
        self._fails: Dict[str, List[float]] = {}

    def _prune_fails(self, ip: str, now: float) -> List[float]:
        arr = [t for t in self._fails.get(ip, []) if now - t < self.LOCK_WINDOW_SEC]
        if arr:
            self._fails[ip] = arr
        else:
            self._fails.pop(ip, None)
        return arr

    def is_rate_limited(self, ip: str) -> Tuple[bool, int]:
        now = time.time()
        with self._lock:
            arr = self._prune_fails(ip, now)
            if len(arr) >= self.MAX_FAILS:
                wait_sec = max(1, int(self.LOCK_WINDOW_SEC - (now - arr[0])))
                return True, wait_sec
        return False, 0

    def record_failure(self, ip: str) -> None:
        now = time.time()
        with self._lock:
            arr = self._prune_fails(ip, now)
            arr.append(now)
            self._fails[ip] = arr

    def clear_failures(self, ip: str) -> None:
        with self._lock:
            self._fails.pop(ip, None)

    def check_credentials(self, user: str, password: str) -> bool:
        if not self.enabled:
            return True
        user_ok = hmac.compare_digest(user.strip().encode("utf-8"), self.username.encode("utf-8"))
        pass_ok = verify_password_pbkdf2(password, self.password_hash)
        return user_ok and pass_ok

    def create_session_token(self, user: str) -> str:
        exp = int(time.time()) + self.SESSION_TTL_SEC
        u_b64 = base64.urlsafe_b64encode(user.encode("utf-8")).decode("ascii")
        payload = f"{u_b64}.{exp}"
        sig = hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_session_token(self, token: str) -> Optional[str]:
        if not self.enabled:
            return "local"
        if not token:
            return None
        try:
            u_b64, exp_s, sig = token.split(".", 2)
            payload = f"{u_b64}.{exp_s}"
            expected_sig = hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                return None
            if int(exp_s) < int(time.time()):
                return None
            user = base64.urlsafe_b64decode(u_b64.encode("ascii")).decode("utf-8")
            if not hmac.compare_digest(user.encode("utf-8"), self.username.encode("utf-8")):
                return None
            return user
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Threaded HTTP Server & Request Handler
# ---------------------------------------------------------------------------

class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(manager: ModelManager, auth: AuthManager):
    gen_lock = threading.Lock()

    class StudioHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[WebUI] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def _client_ip(self) -> str:
            xff = self.headers.get("X-Forwarded-For", "")
            if xff:
                return xff.split(",")[0].strip()
            return str(self.client_address[0]) if self.client_address else "unknown"

        def _is_https(self) -> bool:
            proto = (self.headers.get("X-Forwarded-Proto") or "").lower()
            return proto == "https"

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")

        def _current_user(self) -> Optional[str]:
            if not auth.enabled:
                return "local"
            raw_cookie = self.headers.get("Cookie", "")
            if not raw_cookie:
                return None
            jar = http.cookies.SimpleCookie()
            try:
                jar.load(raw_cookie)
            except Exception:
                return None
            morsel = jar.get(auth.COOKIE_NAME)
            if morsel is None:
                return None
            return auth.verify_session_token(morsel.value)

        def _require_auth(self, redirect_login: bool = False) -> bool:
            if self._current_user() is not None:
                return True
            if redirect_login:
                self.send_response(302)
                self.send_header("Location", "/login")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self._send_security_headers()
                self.end_headers()
            else:
                self._send_json({"error": "Требуется авторизация"}, status=401)
            return False

        def _send_json(self, data: Any, status: int = 200, extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path, content_type: Optional[str] = None) -> None:
            if not file_path.exists() or not file_path.is_file():
                self._send_json({"error": "Not found"}, status=404)
                return
            data = file_path.read_bytes()
            ctype = content_type
            if not ctype:
                ctype, _ = mimetypes.guess_type(str(file_path))
                if not ctype:
                    ctype = "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                    ctype = f"{ctype}; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 20 * 1024 * 1024))
            return json.loads(raw.decode("utf-8"))

        def _handle_sse_stream(self, params: Dict[str, Any]) -> None:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._send_security_headers()
            self.end_headers()

            def emit(event_name: str, data: Dict[str, Any]) -> None:
                chunk = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            try:
                with gen_lock:
                    for ev_name, ev_data in generate_stream_events(manager, params):
                        emit(ev_name, ev_data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Client clicked Stop/Cancel — abort cleanly!
                return
            except Exception as exc:
                try:
                    emit("error", {"message": str(exc)})
                except OSError:
                    pass

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/login":
                if not auth.enabled or self._current_user() is not None:
                    self.send_response(302)
                    self.send_header("Location", "/")
                    self.send_header("Content-Length", "0")
                    self._send_security_headers()
                    self.end_headers()
                    return
                self._send_file(STATIC_DIR / "login.html")
                return

            if path == "/api/auth/status":
                user = self._current_user()
                self._send_json({"auth_enabled": auth.enabled, "authenticated": user is not None, "user": user if auth.enabled else None})
                return

            if path == "/api/health":
                if auth.enabled and self._current_user() is None:
                    self._send_json({"ok": True, "auth_required": True})
                    return
                self._send_json({
                    "ok": True,
                    "auth_enabled": auth.enabled,
                    "mock": manager.mock_mode,
                    "device": manager.device_label(),
                    "loaded_checkpoint": manager.loaded_checkpoint,
                    "ctc_reranker_available": (CHECKPOINTS_DIR / "ctc_reranker" / "best.pt").exists(),
                    "template_available": TEMPLATE_PDF_PATH.exists(),
                    "a4": {
                        "width": GN_A4_W,
                        "height": GN_A4_H,
                        "first_ruled_y": GN_FIRST_RULED_Y,
                        "line_spacing": GN_LINE_SPACING,
                        "num_lines": GN_NUM_LINES,
                    },
                })
                return

            if path == "/" or path == "/index.html":
                if not self._require_auth(redirect_login=True):
                    return
                self._send_file(STATIC_DIR / "index.html")
                return

            if path.startswith("/static/"):
                if not self._require_auth(redirect_login=False):
                    return
                rel = path[len("/static/"):]
                asset = STATIC_ASSETS.get(rel)
                if asset is None:
                    self._send_json({"error": "Not found"}, status=404)
                    return
                asset_path, asset_ctype = asset
                self._send_file(asset_path, content_type=asset_ctype)
                return

            if path == "/api/checkpoints":
                if not self._require_auth(redirect_login=False):
                    return
                ckpts, default_id = discover_checkpoints()
                self._send_json({"checkpoints": ckpts, "default": default_id})
                return

            if path == "/api/generate-stream":
                if not self._require_auth(redirect_login=False):
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                params = {k: v[0] for k, v in qs.items() if v}
                if "include_header" in params:
                    params["include_header"] = str(params["include_header"]).lower() in ("1", "true", "yes")
                self._handle_sse_stream(params)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/login":
                if not auth.enabled:
                    self._send_json({"ok": True})
                    return
                ip = self._client_ip()
                limited, wait_sec = auth.is_rate_limited(ip)
                if limited:
                    mins = max(1, math.ceil(wait_sec / 60))
                    self._send_json({"error": f"Слишком много неудачных попыток. Повторите через ~{mins} мин."}, status=429)
                    return
                try:
                    body = self._read_json_body()
                except Exception:
                    self._send_json({"error": "Неверный формат запроса"}, status=400)
                    return
                u = str(body.get("username", ""))
                pw = str(body.get("password", ""))
                if not auth.check_credentials(u, pw):
                    auth.record_failure(ip)
                    time.sleep(0.35)
                    self._send_json({"error": "Неверный логин или пароль."}, status=401)
                    return
                auth.clear_failures(ip)
                token = auth.create_session_token(auth.username)
                cookie = f"{auth.COOKIE_NAME}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={auth.SESSION_TTL_SEC}"
                if self._is_https():
                    cookie += "; Secure"
                self._send_json({"ok": True, "user": auth.username}, extra_headers=[("Set-Cookie", cookie)])
                return

            if path == "/api/logout":
                cookie = f"{auth.COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
                if self._is_https():
                    cookie += "; Secure"
                self._send_json({"ok": True}, extra_headers=[("Set-Cookie", cookie)])
                return

            if not self._require_auth(redirect_login=False):
                return

            if path == "/api/generate-stream":
                try:
                    params = self._read_json_body()
                except Exception as exc:
                    self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                    return
                self._handle_sse_stream(params)
                return

            if path == "/api/regenerate-line":
                try:
                    params = self._read_json_body()
                except Exception as exc:
                    self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                    return
                try:
                    with gen_lock:
                        result = regenerate_single_line(manager, params)
                    self._send_json(result)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            if path == "/api/export/goodnotes":
                try:
                    payload = self._read_json_body()
                    gn_bytes = build_goodnotes_bytes(payload)
                except Exception as exc:
                    self._send_json({"error": f"GoodNotes export failed: {exc}"}, status=500)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", 'attachment; filename="handwriting_a4.goodnotes"')
                self.send_header("Content-Length", str(len(gn_bytes)))
                self.send_header("Cache-Control", "no-store")
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(gn_bytes)
                return

            self._send_json({"error": "Not found"}, status=404)

    return StudioHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="GoodNotes Handwriting AI Local Web Studio")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--mock", action="store_true", help="Run in zero-GPU synthetic calligraphy mode")
    parser.add_argument("--auth-user", type=str, default=os.environ.get("WEB_AUTH_USER", ""))
    parser.add_argument("--auth-pass-hash", type=str, default=os.environ.get("WEB_AUTH_PASS_HASH", ""))
    parser.add_argument("--auth-pass", type=str, default=os.environ.get("WEB_AUTH_PASS", ""))
    parser.add_argument("--hash-password", type=str, default="", help="Print PBKDF2 hash for given password and exit")
    args = parser.parse_args()

    if args.hash_password:
        print(hash_password_pbkdf2(args.hash_password))
        return

    (ROOT / ".tmp").mkdir(parents=True, exist_ok=True)
    auth = AuthManager(
        username=args.auth_user,
        password_hash=args.auth_pass_hash,
        password_plain=args.auth_pass,
        secret=os.environ.get("WEB_AUTH_SECRET", ""),
    )
    manager = ModelManager(device_pref=args.device, mock_mode=args.mock)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager, auth))

    mode_str = "MOCK (0 VRAM)" if args.mock else f"LIVE ({args.device})"
    auth_str = f"AUTH=ON (user={auth.username})" if auth.enabled else "AUTH=OFF (local)"
    print("============================================================", flush=True)
    print(f"  GoodNotes Handwriting AI Studio  |  {mode_str}  |  {auth_str}", flush=True)
    print(f"  http://{args.host}:{args.port}", flush=True)
    print("============================================================", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebUI] Shutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
