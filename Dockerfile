# Luna Light 1 — Dockerfile FROM SCRATCH v2 Smart
# No API keys needed, own LLM, Crawl4AI + trafilatura, CAG > RAG, conversational, background training

FROM python:3.11-slim

WORKDIR /app

# System deps for trafilatura, lxml, crawl4ai playwright
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libxml2-dev \
    libxslt1-dev \
    libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 libxkbcommon0 \
    libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 libcairo2 libasound2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install torch CPU first for Railway trial (saves memory)
# Build command in Railway: NO NEED TO CHANGE if using Dockerfile (Railway ignores build cmd and uses Dockerfile)
# If Nixpacks (no Dockerfile): build cmd pip install -r requirements.txt works, no change needed
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Try install playwright browsers for Crawl4AI (optional, but useful for JS-heavy crawling)
# Ignore failure on Railway free tier to keep build fast
RUN playwright install chromium || echo "Playwright install failed, skipping (Crawl4AI will fallback to trafilatura)"

# Try crawl4ai setup (may fail without browsers, okay)
RUN crawl4ai-setup || echo "crawl4ai-setup failed, okay for demo"

COPY . .

# Pre-create dirs
RUN mkdir -p training_data/checkpoints/pretrain training_data/checkpoints/sft training_data

# Expose — Railway sets PORT dynamically
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD python -c "import requests, os; requests.get(f\"http://localhost:{os.getenv('PORT','8000')}/health\", timeout=5)" || exit 1

# Start command — Railway overrides $PORT
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]

# Notes:
# Build command: DO NOT CHANGE. Dockerfile builder ignores it. Nixpacks default pip install -r requirements.txt works.
# Start command: uvicorn app.main:app --host 0.0.0.0 --port $PORT
# No env vars needed, no API keys, own LLM.
# To train in background and leave Railway running: POST /train?variant=tiny (starts background thread, web stays responsive)
# See RAILWAY_GUIDE.md v2
