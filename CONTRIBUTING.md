# Contributing

Contributions are welcome! Please keep pull requests focused, clean, and free of any personal handwriting data or notebooks.

## Local development

```bash
python3 -m py_compile web/server.py scripts/fast_batch_sampler.py scripts/stroke_ctc.py tests/test_studio.py
python3 -m unittest discover -s tests -v
```

To test the UI locally without installing PyTorch:

```bash
python3 web/server.py --mock
```

## Pull request guidelines

1. Fork the repository and create a short-lived branch from `main`.
2. Never commit personal `.goodnotes` files, handwriting stroke datasets, transcripts, `style_primes.json`, or `.env` files.
3. Add or update unit tests in `tests/` using synthetic text only.
4. Keep `README.md`, `docs/README.ru.md`, and `.env.example` aligned with any configuration or API changes.
