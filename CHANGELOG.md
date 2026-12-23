# Changelog

All notable changes are documented here. This project follows [Semantic Versioning](https://semver.org/) and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-23

### Added

- Local Web Studio (`web/server.py` + responsive frontend) supporting real-time SSE stroke streaming (`live`), multi-bias Best-of-N with 2 MB BiGRU-CTC reranking (`hq`), multi-page A4 wrapping, single-line click regeneration, PNG download, and zero-GPU `--mock` mode.
- Native editable GoodNotes 6 (`.goodnotes`, Schema 24) export with wide-ruled A4 PDF paper template, Catmull-Rom Apple Pencil smoothing, and precision baseline locking.
- Bundled compact German + English LSTM+MDN checkpoints (`v10_compact/best_ema`, `v8_compact/best_raw`) and BiGRU-CTC reranker (`ctc_reranker/best.pt`).
- Optional PBKDF2-SHA256 login authentication, signed `HttpOnly` sessions, and IP rate limiting.
- Lean CPU-only Docker container and Compose deployment configuration.
- Automated unit tests, CI, CodeQL, Dependabot, and community documentation.
