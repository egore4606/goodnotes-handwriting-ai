"""Unit tests for GoodNotes Handwriting AI Web Studio (CPU/mock, zero personal data)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "web"))
sys.path.insert(0, str(ROOT / "external" / "inkbridge" / "src"))

import server  # noqa: E402


class TestStudioCore(unittest.TestCase):
    def test_checkpoint_discovery_finds_bundled_models(self) -> None:
        ckpts, default_id = server.discover_checkpoints()
        ids = [c["id"] for c in ckpts]
        self.assertIn("v10_compact/best_ema", ids)
        self.assertIn("v8_compact/best_raw", ids)
        self.assertEqual(default_id, "v10_compact/best_ema")
        self.assertTrue((server.CHECKPOINTS_DIR / "ctc_reranker" / "best.pt").is_file())

    def test_static_assets_allowlist_blocks_traversal(self) -> None:
        self.assertIn("app.js", server.STATIC_ASSETS)
        self.assertIn("style.css", server.STATIC_ASSETS)
        self.assertNotIn("../server.py", server.STATIC_ASSETS)
        for asset_path, _ctype in server.STATIC_ASSETS.values():
            self.assertTrue(asset_path.is_file())

    def test_no_personal_style_primes_bundled(self) -> None:
        self.assertFalse((server.CHECKPOINTS_DIR / "style_primes.json").exists())
        server._PRIMES_CACHE = None
        self.assertEqual(server._get_local_style_primes(), {})

    def test_wrap_document_lines_multipage_and_header(self) -> None:
        long_text = "\n".join(f"Line {i}: Digitalisierung und Schule im Wandel." for i in range(40))
        tasks, truncated, total_pages = server.wrap_document_lines(
            text=long_text,
            title="Test Note",
            date="01.01.2026",
            include_header=True,
        )
        self.assertFalse(truncated)
        self.assertGreaterEqual(total_pages, 2)
        self.assertEqual(tasks[0]["align"], "left")
        self.assertEqual(tasks[1]["align"], "right")
        self.assertEqual(tasks[0]["slot_k"], 0)
        self.assertEqual(tasks[1]["slot_k"], 0)

    def test_split_line_balanced(self) -> None:
        chunks = server.split_line_balanced(
            "A well-trained handwriting model captures natural slant across ruled lines.",
            max_chunk_chars=38,
        )
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= 45 for c in chunks))

    def test_smooth_and_baseline_lock(self) -> None:
        raw = [(float(i * 6), 100.0 + (i % 3) * 4.0) for i in range(20)]
        smoothed = server.smooth_apple_pencil_stroke(raw)
        self.assertGreater(len(smoothed), len(raw))
        locked = server.lock_line_precision_baseline([smoothed], target_ruled_y=137.0)
        self.assertEqual(len(locked), 1)
        self.assertEqual(len(locked[0]), len(smoothed))

    def test_auth_manager_pbkdf2_sessions_and_rate_limit(self) -> None:
        pw_hash = server.hash_password_pbkdf2("correct-horse-battery-staple", iterations=10_000)
        auth = server.AuthManager(username="demo", password_hash=pw_hash, secret="test-secret-key")
        self.assertTrue(auth.enabled)
        self.assertTrue(auth.check_credentials("demo", "correct-horse-battery-staple"))
        self.assertFalse(auth.check_credentials("demo", "wrong-password"))
        self.assertFalse(auth.check_credentials("other", "correct-horse-battery-staple"))

        token = auth.create_session_token("demo")
        self.assertEqual(auth.verify_session_token(token), "demo")
        self.assertIsNone(auth.verify_session_token(token + "tampered"))

        for _ in range(auth.MAX_FAILS):
            auth.record_failure("203.0.113.10")
        limited, wait_sec = auth.is_rate_limited("203.0.113.10")
        self.assertTrue(limited)
        self.assertGreater(wait_sec, 0)
        auth.clear_failures("203.0.113.10")
        self.assertFalse(auth.is_rate_limited("203.0.113.10")[0])

    def test_mock_generation_and_goodnotes_export_roundtrip(self) -> None:
        from inkbridge.formats.goodnotes import read_goodnotes, verify_goodnotes

        mgr = server.ModelManager(device_pref="cpu", mock_mode=True)
        events = list(
            server.generate_stream_events(
                mgr,
                {
                    "text": "Hallo Welt! Modern AI writes native strokes.",
                    "title": "Sample",
                    "date": "01.01.2026",
                    "include_header": True,
                    "mode": "hq",
                    "seed": 42,
                },
            )
        )
        names = [e[0] for e in events]
        self.assertEqual(names[0], "start")
        self.assertEqual(names[-1], "done")

        page_strokes = []
        for ev_name, payload in events:
            if ev_name == "line":
                page_strokes.extend(payload["strokes"])
        self.assertGreater(len(page_strokes), 0)

        gn_bytes = server.build_goodnotes_bytes({"title": "Sample Note", "strokes": page_strokes})
        self.assertGreater(len(gn_bytes), 500)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sample.goodnotes"
            out_path.write_bytes(gn_bytes)
            report = verify_goodnotes(out_path)
            self.assertTrue(report.get("verified"), f"GoodNotes verification failed: {report}")
            doc = read_goodnotes(out_path)
            self.assertEqual(len(doc.pages), 1)
            self.assertGreater(len(doc.pages[0].strokes), 0)


if __name__ == "__main__":
    unittest.main()
