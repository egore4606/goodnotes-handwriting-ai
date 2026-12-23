<div align="center">

# ✍️ GoodNotes Handwriting AI

**Online handwriting synthesis (pen trajectories) with a real-time Web Studio and native editable GoodNotes 6 (`.goodnotes`) A4 export.**

[English](README.md) · [Русский](docs/README.ru.md)

[![CI](https://github.com/egore4606/goodnotes-handwriting-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/egore4606/goodnotes-handwriting-ai/actions/workflows/ci.yml)
[![CodeQL](https://github.com/egore4606/goodnotes-handwriting-ai/actions/workflows/codeql.yml/badge.svg)](https://github.com/egore4606/goodnotes-handwriting-ai/actions/workflows/codeql.yml)
[![Release](https://img.shields.io/github/v/release/egore4606/goodnotes-handwriting-ai?display_name=tag)](https://github.com/egore4606/goodnotes-handwriting-ai/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

> [!NOTE]
> The model synthesizes true vector pen trajectories `(dx, dy, eos)` rather than raster images. Exported `.goodnotes` files (GoodNotes 6 Schema 24) contain native strokes that can be erased, selected with the lasso tool, recolored, and edited directly on an iPad.

## What it does

GoodNotes Handwriting AI combines an Alex Graves LSTM+MDN online handwriting synthesizer (extended with German characters `ä, ö, ü, Ä, Ö, Ü, ß`), a lightweight 2 MB online BiGRU-CTC candidate reranker, and a zero-framework Web Studio with native multi-page GoodNotes 6 A4 export.

| Capability | Behavior |
| --- | --- |
| 🖋️ True vector strokes | Generates online `(dx, dy, eos)` trajectories with Catmull-Rom Apple Pencil smoothing and precision baseline locking onto A4 wide-ruled lines |
| 🌐 Multi-page Web Studio | Self-hosted Python `ThreadingHTTPServer` UI (`web/server.py`) with zero external web frameworks, responsive desktop & iPad Safari layout |
| ⚡ Live & HQ CTC modes | **Live mode** streams pen strokes via SSE in real time; **HQ mode** runs multi-bias batched Best-of-N generation ranked by a 2 MB BiGRU-CTC scorer |
| ↻ Click-to-rewrite line | Click any rendered line directly on the A4 canvas to regenerate just that line with a fresh seed |
| 📄 Native GoodNotes 6 export | Packs multi-page strokes onto a wide-ruled A4 PDF background (`data/templates/goodnotes_a4_wide_ruled.pdf`) into verified `.goodnotes` (Schema 24) archives and high-res PNGs |
| 🧠 Bundled lightweight weights | Ships ready-to-run compact checkpoints (`~14.5 MB` generator + `~2 MB` CTC reranker) that run on CPU or GPU (`~200–350 MB` VRAM) |
| 🔐 Optional built-in auth | PBKDF2-SHA256 login, HMAC-signed `HttpOnly` sessions, brute-force IP rate limiting, or clean delegation to a reverse proxy on `127.0.0.1` |
| 🧪 Zero-GPU mock mode | `--mock` runs synthetic cursive rendering for instant UI/export testing without PyTorch or a GPU |

```mermaid
flowchart LR
    A[Text & layout controls<br/>Web Studio UI] -->|POST /api/generate-stream| B[web/server.py]
    B --> C[LSTM+MDN Synthesizer<br/>checkpoints/v10_compact]
    C -->|Multi-bias candidates| D[2 MB BiGRU-CTC Reranker<br/>checkpoints/ctc_reranker]
    D --> E[Baseline lock &<br/>Catmull-Rom smoothing]
    E -->|SSE stroke stream| A
    A -->|POST /api/export/goodnotes| F[InkBridge Schema 24 Writer<br/>+ A4 wide-ruled PDF]
    F --> G[Editable .goodnotes file]
```

## Quick start

### Option 1: Docker Compose (CPU, ready out of the box)

```bash
git clone https://github.com/egore4606/goodnotes-handwriting-ai.git
cd goodnotes-handwriting-ai
cp .env.example .env
docker compose up -d --build
```

Open `http://127.0.0.1:7860` in your browser and check health:

```bash
curl http://127.0.0.1:7860/api/health
```

> [!IMPORTANT]
> `docker-compose.yml` binds the server to `127.0.0.1:7860` by default and caps memory to `1536m` (`2.0` CPUs). If you expose the studio beyond localhost, enable the built-in PBKDF2 auth or put it behind an authenticated HTTPS reverse proxy.

### Option 2: Local Python virtual environment (GPU or CPU)

```bash
git clone https://github.com/egore4606/goodnotes-handwriting-ai.git
cd goodnotes-handwriting-ai
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
pip install -e external/inkbridge
```

Install PyTorch matching your hardware (pick one):

- **CPU-only:**
  ```bash
  pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
  ```
- **NVIDIA RTX 20 / 30 / 40 / 50 series (CUDA 12.4):**
  ```bash
  pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
  ```
- **NVIDIA GTX 10-series (Pascal `sm_61`, e.g. GTX 1050 Ti / 1060 / 1080):**
  ```bash
  pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
  ```

> [!TIP]
> PyTorch `2.6.0` (or `2.5.1` on Pascal GPUs) retains `torch.jit.script_method` required by `pytorch-hst`.

Start the Web Studio:

```bash
# Localhost only
python web/server.py --host 127.0.0.1 --port 7860 --device auto

# Accessible on your LAN (e.g. from iPad Safari)
python web/server.py --host 0.0.0.0 --port 7860 --device auto

# Instant zero-GPU preview mode (no PyTorch required)
python web/server.py --mock
```

On Windows PowerShell, you can also use the launcher script:

```powershell
.\start_web_ui.ps1        # Localhost only
.\start_web_ui.ps1 -Lan   # Accessible on your LAN / iPad
.\start_web_ui.ps1 -Mock  # Zero-GPU preview mode
```

## Bundled models

The repository includes compact, ready-to-use model weights (pure PyTorch parameter tensors — no personal handwriting samples, transcripts, or source notebooks are included):

| Path | Size | Role |
| --- | --- | --- |
| `checkpoints/v10_compact/best_ema/` | ~14.5 MB | Default German + English LSTM+MDN handwriting synthesizer (`87`-char alphabet incl. `äöüÄÖÜß`) |
| `checkpoints/v8_compact/best_raw/` | ~14.5 MB | Alternative compact German + English checkpoint |
| `checkpoints/ctc_reranker/best.pt` | ~2.0 MB | Online BiGRU-CTC candidate reranker used in HQ mode |
| `external/pytorch-hst/checkpoints/Epoch_56/` | ~14.4 MB | Upstream IAM-OnDB base checkpoint (`pytorch-hst`) |

If you maintain your own private style-priming exemplars locally, place them at `checkpoints/style_primes.json` (gitignored); the server loads them automatically when present and runs cleanly without them when absent.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST_BIND` | `127.0.0.1` | Host interface bound by Docker Compose |
| `HOST_PORT` | `7860` | Host port mapped by Docker Compose |
| `WEB_AUTH_USER` | empty | Optional login username (enables built-in PBKDF2 authentication when paired with `WEB_AUTH_PASS_HASH`) |
| `WEB_AUTH_PASS_HASH` | empty | PBKDF2-SHA256 hash generated via `python web/server.py --hash-password "your-password"` |
| `WEB_AUTH_SECRET` | auto-generated | HMAC session signing secret (persisted in `.tmp/.auth_secret` if unset) |
| `OMP_NUM_THREADS` | `2` | OpenMP thread limit for CPU inference |
| `MKL_NUM_THREADS` | `2` | MKL thread limit for CPU inference |
| `OPENBLAS_NUM_THREADS` | `2` | OpenBLAS thread limit for CPU inference |

## HTTP API endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Web Studio interface |
| `/api/health` | `GET` | Service status, device, loaded checkpoint, and A4 geometry |
| `/api/checkpoints` | `GET` | Discovered checkpoints in `checkpoints/` |
| `/api/generate-stream` | `POST` / `GET` | Server-Sent Events stream of generated strokes (`live` or `hq` mode) |
| `/api/regenerate-line` | `POST` | Regenerate a single clicked A4 line with a fresh seed |
| `/api/export/goodnotes` | `POST` | Build and download a verified native GoodNotes 6 `.goodnotes` archive |
| `/api/login`, `/api/logout`, `/api/auth/status` | `POST` / `GET` | Built-in session authentication (when enabled) |

## Security and privacy

- **No personal data in repository:** All training notebooks, handwriting samples, transcripts, and `style_primes.json` are excluded from version control and Docker contexts.
- **Built-in authentication:** When `WEB_AUTH_USER` and `WEB_AUTH_PASS_HASH` are configured, the server enforces PBKDF2-SHA256 password verification, signed `HttpOnly; SameSite=Lax` cookies (`Secure` behind HTTPS proxies), and IP-based login rate limiting (5 failures per 10 minutes).
- **Security headers:** All responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- Report security issues privately via [SECURITY.md](SECURITY.md).

## Development and testing

Run syntax verification and the CPU/mock unit test suite (including end-to-end GoodNotes 6 Schema 24 export verification):

```bash
python3 -m py_compile web/server.py scripts/fast_batch_sampler.py scripts/stroke_ctc.py tests/test_studio.py
python3 -m unittest discover -s tests -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Attribution and license

This project bundles two MIT-licensed upstream components in `external/`:

- [pytorch-handwriting-synthesis-toolkit](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit) (MIT License) — Alex Graves SynthesisNetwork implementation and IAM-OnDB base model.
- [InkBridge](external/inkbridge/LICENSE) (MIT License) — GoodNotes 6 Schema 24 binary reader, writer, and verifier.

Released under the [MIT License](LICENSE).
