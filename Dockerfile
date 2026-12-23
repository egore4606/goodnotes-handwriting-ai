FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TEMP=/app/.tmp \
    TMP=/app/.tmp \
    TMPDIR=/app/.tmp \
    TORCH_HOME=/app/.cache/torch \
    HF_HOME=/app/.cache/hf \
    PYTHONPYCACHEPREFIX=/app/.cache/pycache \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4

WORKDIR /app

# Install CPU-only PyTorch 2.6.0 (retains torch.jit.script_method used by pytorch-hst) + all runtime deps
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0" \
    && pip install --no-cache-dir "numpy>=1.26,<3" "Pillow>=10.0" "pypdf>=4.0.0" "h5py>=3.10" "matplotlib>=3.8" "svgwrite>=1.4"

# Copy application code, vendored model/export packages, weights, and A4 PDF template
COPY external/pytorch-hst/handwriting_synthesis /app/external/pytorch-hst/handwriting_synthesis
COPY external/inkbridge/src /app/external/inkbridge/src
COPY scripts/fast_batch_sampler.py /app/scripts/fast_batch_sampler.py
COPY scripts/stroke_ctc.py /app/scripts/stroke_ctc.py
COPY web /app/web
COPY checkpoints /app/checkpoints
COPY data/templates/goodnotes_a4_wide_ruled.pdf /app/data/templates/goodnotes_a4_wide_ruled.pdf

RUN mkdir -p /app/.tmp /app/.cache

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=3)" || exit 1

CMD ["python", "web/server.py", "--host", "0.0.0.0", "--port", "7860", "--device", "cpu"]
