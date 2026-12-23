## Summary

<!-- What changed and why? Keep the pull request focused. -->

## Verification

- [ ] `python3 -m py_compile web/server.py scripts/fast_batch_sampler.py scripts/stroke_ctc.py tests/test_studio.py`
- [ ] `python3 -m unittest discover -s tests -v`
- [ ] Docker image builds cleanly (if container or runtime files changed)

## Safety & privacy checklist

- [ ] No personal `.goodnotes` notebooks, handwriting samples, transcripts, `style_primes.json`, or `.env` files are included
- [ ] Synthetic text only in tests and demo presets
- [ ] Configuration or API changes are documented in `.env.example` and `README.md`
