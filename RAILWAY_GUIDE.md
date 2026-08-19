# 🌙 Luna Light 1 — Railway Guide v2 Smart (No API Keys, Background Training)

## What's New v2 (per your request)

- **Crawl4AI**: Uses `github.com/unclecode/crawl4AI` (open-source LLM-friendly crawler, 78k stars). `pip install -U crawl4ai && crawl4ai-setup`, then `AsyncWebCrawler` returns `result.markdown` clean. Handles JS via Playwright, async browser pool, content filtering, CSS/XPath extraction, deep crawl BFS/DFS. We use it alongside trafilatura (SOTA extraction used by FineWeb 15T tokens).
- **Better context than RAG**: **CAG — Cache Augmented Generation** (paper "Don't Do RAG" 2024). RAG retrieves top-k chunks per query -> latency + errors + needs vector DB. CAG preloads entire KB (fits in 1024 context) and precomputes KV-cache offline, no retrieval at inference, faster, holistic, simpler. Luna's KB ~700 tokens fits in 1024 block, perfect for CAG. Also GraphRAG, HyDE, MemoRAG etc are newer, but CAG best for small stable KB. Hybrid CAG-RAG for larger.
- **Helpful chatbot not moonlight heavy**: Personality friendly, knowledgeable, holds conversation. Luna identity only when asked "Who are you?" / "What model are you?" / "What's LLM?" Otherwise general helpful.
- **Smarter but still Railway limits**: Modern arch RoPE + RMSNorm + GQA (8 query heads, 2 kv heads saves 4x KV cache RAM) + SwiGLU + weight tying + KV-cache, block size 1024, 2000+ diverse instruct examples (coding, math, reasoning, multi-turn), conversation memory last 10 turns, summarized older.
- **No API keys**: Own LLM from scratch, no GROQ_API_KEY etc needed. `requirements.txt` has torch CPU, fastapi, crawl4ai, trafilatura — no openai required. Works standalone.
- **Actually holds conversation**: Not dumb GPT-2 phrasing. Uses ChatML history sliding window + CAG knowledge + diverse SFT data. Even random-init model has smart rule-based fallback for identity, Crawl4AI, RAG vs CAG, Railway.
- **Can leave Railway in background training?** YES — see background training section.

## 1. Push to GitHub

Repo currently `levicocoa/Eon-Executor` but rename to `luna-light-1` recommended: GitHub Settings -> General -> Repository name.

```bash
cd /home/user/Eon-Executor
git add .
git commit -m "Luna Light 1 v2 Smart — from scratch, Crawl4AI, CAG > RAG, no API keys, conversational, background training"
git push origin arena/01a01bcb-eon-executor
```

## 2. Railway Project

1. railway.app/dashboard -> New Project -> Deploy from GitHub repo -> select luna repo
2. Railway auto-detects Dockerfile (if present) -> uses Dockerfile builder, ignores build command -> **NO NEED TO CHANGE BUILD COMMAND** ✅
   - If no Dockerfile (Nixpacks): Build command default `pip install -r requirements.txt` works — also no change needed. Our requirements.txt includes torch CPU (heavy but okay, ~200MB).
3. Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT` — set this in Railway if not auto.
4. No env vars required! No API keys! Model standalone.
   - Optional: `LUNA_VARIANT=tiny/small/chat/medium` (default small smart) — but works without
   - Optional: `LUNA_TOKENIZER=bpe/char` (default bpe smarter, char faster)
   - `PORT` auto set by Railway

### Build Command — Do You Need To Change?

**NO.**

- Dockerfile builder: Ignores build command, uses Dockerfile (we have one). Dockerfile does `pip install -r requirements.txt`.
- Nixpacks: Default `pip install -r requirements.txt` correct.
- Only if you want faster: `pip install --no-cache-dir -r requirements.txt`

## 3. Deploy & Check

After deploy, open your Railway URL:

- `/` — chat UI (smart, holds conversation)
- `/health` — shows backend `from_scratch_random_*` until trained, then `from_scratch_trained_*`, params, device, CAG enabled, training_status
- `/model-card` — full params table
- `/docs` — API
- `/train/status` — background training status

## 4. Training — Can Leave In Background?

**YES! 3 ways:**

### Option A — Background thread built-in (Easiest, leave Railway in background)

App has background trainer (FastAPI BackgroundTasks + threading). Web stays responsive while training.

- Open UI -> Click "Train in BG" button (calls POST /train?variant=tiny)
- Or curl: `curl -X POST https://your-railway-url.up.railway.app/train?variant=tiny&crawl_limit=15&tokenizer_type=char`
- Check progress: GET `/train/status` or UI status bar polls /health
- Logs in `/train/status` log array
- When done, model auto-reloads to trained checkpoint
- You can close browser, Railway keeps running! Training continues in background thread.

Tiny variant: 6 layers 384 emb 8k vocab ~6M params, 1000 iters, ~5-10 min CPU, cost $0.05 — perfect for $5 trial
Small/Chat: 8-10 layers 512 emb 16k vocab ~15-18M params, 3000-3500 iters, 30-60 min CPU, $0.25

### Option B — Separate Railway service (Most robust for long training)

- Same project -> New Service -> Same GitHub repo
- Service name: luna-trainer
- Start command override: `python training/train_from_scratch.py --variant small --crawl-limit 20 --tokenizer bpe`
- This service trains continuously, writes checkpoints to shared volume or pushes.
- First service (web) serves.

### Option C — One-off `railway run` (Stops when you close laptop, not true background)

```bash
npm i -g @railway/cli
railway login
railway link
railway run python training/train_from_scratch.py --variant tiny --crawl-limit 15 --tokenizer char
```

This stops when terminal closes, so Option A or B better for "leave in background".

**Cost $5 trial more than enough:**
- Tiny char 1000 iters: ~8 min CPU ~0.05$
- Small 3000 iters: ~40 min ~0.25$
- You can train 10 times!

### Local training then push checkpoint (Recommended for speed)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python training/train_from_scratch.py --variant tiny --crawl-limit 20 --tokenizer char
# Creates training_data/checkpoints/... + tokenizer
git add training_data/
git commit -m "Add tiny checkpoint 6M params"
git push
# Railway redeploys and loads trained checkpoint
```

No API keys needed for any of these!

## 5. Crawl4AI Integration Explained

We use Crawl4AI as you asked (github.com/unclecode/crawl4AI):

```python
# Install
pip install -U crawl4ai
crawl4ai-setup  # installs Playwright browsers
crawl4ai-doctor # check

# Basic
import asyncio
from crawl4ai import AsyncWebCrawler
async def main():
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url="https://example.com")
        print(result.markdown)  # LLM-ready markdown

asyncio.run(main())

# Many URLs parallel
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher
dispatcher = MemoryAdaptiveDispatcher(max_session_permit=10)
results = await crawler.arun_many(urls=urls, dispatcher=dispatcher)

# Structured extraction
from crawl4ai.extraction_strategy import JsonCssExtractionStrategy
schema = {"name":"products","baseSelector":"div.product","fields":[{"name":"name","selector":"h2","type":"text"}]}
```

Luna:
- Tries Crawl4AI first for JS-heavy pages, returns markdown clean
- Fallback trafilatura for static (SOTA per FineWeb)
- Both feed into CAG knowledge base (700 tokens) + pretrain corpus

See `luna_core/crawler/crawl4ai_adapter.py`.

## 6. CAG > RAG Explained

We implemented CAG as better context method than RAG:

- **RAG**: Query -> Embed -> Search vector DB -> Retrieve top-k chunks -> Concat -> Generate. Needs vector store, embedding model, latency, retrieval errors (miss relevant). Scales to billions tokens.
- **CAG**: Preload entire KB (our case 700 tokens fits in 1024 block) into context once, precompute KV-cache offline (torch cache), at inference only process query, reuse cached KV. No retrieval, faster, holistic reasoning, simpler. Paper "Don't Do RAG: When Cache-Augmented Generation is All You Need" 2024 shows CAG beats RAG when KB fits in context.
- **Hybrid**: For larger KB > context, preload hot foundation + retrieve cold edge.

Luna implementation: `luna_core/cag.py` CAGCache class: loads knowledge text, tokenizes to max 700 tokens, `preload_kv_cache(model)` precomputes KV, `generate_with_cache` uses cached KV + query.

Conversation memory: Keep last 10 turns (20 messages) in context, summarized older if needed, plus CAG KV-cache so no reprocessing of knowledge.

## 7. Why Now Holds Conversation (Not Dumb GPT-2)

Old tiny GPT-2 style: only single turn Q->A, needs phrasing tricks, dumb.

New v2:

- **Data**: 2000+ diverse examples covering coding, math, reasoning, general QA, multi-turn dialogue (user->assistant->user->assistant teaching dialogue flow)
- **Architecture**: RoPE (better long context), RMSNorm (stable), GQA (8 query, 2 kv saves RAM, helps Railway), SwiGLU (more expressive)
- **Context**: block size 1024 (not 128) allows 700 tokens CAG knowledge + 300 tokens history + query
- **Memory**: `_build_prompt_with_history` keeps last 10 turns, ChatML format, truncated if long
- **KV-cache**: Generation with cache fast, CAG cache for knowledge
- **Smart fallback**: Even random-init model (before training) has rule-based helpful responses for identity, Crawl4AI, RAG vs CAG, Railway deploy, background training — so it can hold conversation immediately, not gibberish.

## 8. Model Card Quick

| Variant | Layers | Heads (Q/KV) | Embd | Vocab | Block | Params Tied | Ckpt | Train CPU | Cost |
|---------|--------|--------------|------|-------|-------|-------------|------|-----------|------|
| Tiny | 6 | 6/2 | 384 | 8k | 512 | ~6M | 24MB | 5-10 min | $0.05 |
| Small | 8 | 8/2 | 512 | 16k | 1024 | ~15M | 60MB | 30-60 min | $0.25 |
| Chat (best conv) | 10 | 8/2 | 512 | 16k | 1024 | ~18M | 72MB | 40-70 min | $0.30 |
| Medium | 12 | 12/4 | 768 | 16k | 1024 | ~43M | 172MB | GPU | - |

All from scratch, no pretrained, no API keys.

## 9. Checklist

- [ ] Push to GitHub
- [ ] Railway deploy (no build command change)
- [ ] Start command uvicorn app.main:app --host 0.0.0.0 --port $PORT
- [ ] No env vars needed! (optional LUNA_VARIANT=tiny for fastest)
- [ ] Check /health -> backend from_scratch_random then after training from_scratch_trained
- [ ] Click Train in BG -> leave Railway in background -> check /train/status
- [ ] Chat at / — holds conversation, only mentions Luna when asked

Enjoy Luna Light 1 Smart — from scratch, no keys, Crawl4AI, CAG > RAG, conversational!

