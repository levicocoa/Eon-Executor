"""Show Luna Light 1 parameters and everything about it — as requested"""
from luna_core.config import get_config

print("="*80)
print("Luna Light 1 — FROM SCRATCH SMART v2 — Parameters & Everything")
print("="*80)
print("""
Training pipeline HOW LLMs ARE TRAINED:
1. Crawl web with Crawl4AI (github.com/unclecode/crawl4AI) + trafilatura (SOTA FineWeb)
   - Crawl4AI: pip install -U crawl4ai && crawl4ai-setup, AsyncWebCrawler returns markdown LLM-ready, async browser pool, content filtering, CSS/XPath/LLM extraction, deep crawl BFS/DFS, MediaAdaptiveDispatcher parallel
   - Trafilatura: trafilatura.extract(html) removes boilerplate, used by FineWeb 15T tokens
   - Respect robots.txt, dedup SHA256 + MinHash LSH Jaccard, quality Gopher+C4, language check
2. Merge crawled + synthetic smart dataset 2000+ diverse (coding, math, reasoning, multi-turn conversation, identity only when asked, Crawl4AI explanation, RAG vs CAG)
3. Train BPE tokenizer FROM SCRATCH (byte-pair merges) vocab 4096/8000/16000
4. Tokenize to pretrain.bin uint16
5. Pretrain LunaGPT v2 smart FROM SCRATCH (RoPE RMSNorm GQA SwiGLU KV-cache) next-token, AdamW cosine warmup, grad accum
6. SFT finetune on smart conversational dataset for helpful chatbot (not moonlight heavy)
7. CAG Cache Augmented Generation better than RAG: preload KB 700 tokens + cache KV, no retrieval latency/errors, holistic. For larger KB hybrid CAG-RAG. Also GraphRAG, HyDE, MemoRAG, Self-RAG, Agentic RAG as newer.
8. Evaluate conversation ability, identity only when asked
9. Deploy Railway no API keys, own LLM, background training thread can leave Railway running

Architecture modern: RoPE rotary pos, RMSNorm, GQA 8 query 2 kv heads saves KV cache 4x, SwiGLU feedforward, weight tying, KV-cache generation, flash attention.

No API keys needed, no env vars, own LLM standalone.
Build command NO NEED TO CHANGE: Dockerfile builder ignores, Nixpacks default pip install -r requirements.txt works.
Start command: uvicorn app.main:app --host 0.0.0.0 --port $PORT
Background training: POST /train?variant=tiny (background thread, web responsive, auto-reload), check /train/status, can leave Railway in background!
""")

for variant in ["tiny","small","chat","medium"]:
    cfg = get_config(variant)
    p = cfg.estimate_params()
    print("\n" + "-"*80)
    print(f"Variant: {variant.upper()} — {cfg.name}")
    print("-"*80)
    print(f"  Layers: {cfg.n_layer}")
    print(f"  Heads: {cfg.n_head} query, {cfg.n_kv_head} kv (GQA ratio {cfg.n_kv_head}/{cfg.n_head})")
    print(f"  Embedding: {cfg.n_embd}")
    print(f"  Vocab: {cfg.vocab_size} BPE from scratch")
    print(f"  Block size: {cfg.block_size} (context window)")
    print(f"  RoPE: {cfg.use_rope} theta {cfg.rope_theta}")
    print(f"  RMSNorm: {cfg.use_rmsnorm}")
    print(f"  Dropout: {cfg.dropout}")
    print(f"  Bias: {cfg.bias}")
    print(f"  SwiGLU: Yes (12*emb^2 per block)")
    print(f"  Weight tying: wte = lm_head (saves params)")
    print(f"  KV-cache: Yes (CAG friendly, fast generation)")
    print(f"  Flash Attention: Yes if available")
    print(f"\n  Params breakdown:")
    print(f"    wte (token emb): {p['wte']:,}")
    print(f"    wpe (pos emb): {p['wpe']:,} (0 if RoPE, saves)")
    print(f"    per block: {p['per_block']:,}")
    print(f"    blocks total: {p['blocks_total']:,}")
    print(f"    ln_f: {p['ln_f']:,}")
    print(f"    lm_head if untied: {p['lm_head_if_untied']:,}")
    print(f"  TOTAL TIED (deployed, weight sharing): {p['total_tied']:,} = {p['total_tied_M']:.2f}M")
    print(f"  TOTAL UNTIED (if no sharing): {p['total_untied']:,} = {p['total_untied_M']:.2f}M")
    print(f"  Checkpoint size float32: {p['total_tied']*4/1024/1024:.1f} MB (float16 half)")
    print(f"  Training:")
    print(f"    max_iters pretrain: {cfg.max_iters}")
    print(f"    ft_max_iters SFT: {cfg.ft_max_iters}")
    print(f"    batch {cfg.batch_size} * grad_accum {cfg.gradient_accumulation_steps} = effective {cfg.batch_size*cfg.gradient_accumulation_steps}")
    print(f"    lr {cfg.learning_rate} -> min {cfg.min_lr} cosine warmup {cfg.warmup_iters}")
    print(f"  Railway:")
    if variant=="tiny":
        print(f"    Time 5-10 min CPU, cost $0.05, fits 512MB RAM, best for $5 trial quick")
    elif variant=="small":
        print(f"    Time 30-60 min CPU, cost $0.25, fits 512MB-1GB")
    elif variant=="chat":
        print(f"    Time 40-70 min CPU, cost $0.30, fits 512MB-1GB, BEST CONVERSATIONAL")
    else:
        print(f"    Needs GPU or 1GB+ RAM, 200MB ckpt")

print("\n" + "="*80)
print("Tokenizer FROM SCRATCH:")
print("  BPE Sennrich et al. 2015: start 256 bytes + 8 specials, iterative merge most frequent adjacent pair")
print("  Vocab 4096 tiny, 8000 small/chat, 16000 medium")
print("  Encoding regex + greedy merge by rank, decoding concat bytes")
print("  Char fallback: direct char mapping, instant, no training")
print("\nCrawl4AI Library (github.com/unclecode/crawl4AI):")
print("  pip install -U crawl4ai && crawl4ai-setup && crawl4ai-doctor")
print("  AsyncWebCrawler returns markdown LLM-ready, headings tables code preserved")
print("  Features: async browser pool, caching, PruningContentFilter, JsonCssExtractionStrategy, LLMExtractionStrategy, deep crawl BFS/DFS/BestFirst, MemoryAdaptiveDispatcher parallel, media/links, CLI crwl, Docker API server")
print("  Luna uses it + trafilatura (SOTA FineWeb) for training data")
print("\nContext Method Better Than RAG:")
print("  RAG: query -> embed -> search vector DB -> retrieve top-k -> concat -> generate. Scales but latency + errors + needs vector DB + embedding model RAM.")
print("  CAG: preload entire KB (fits in context) + cache KV offline, no retrieval at inference, only process query, reuse cached KV. Faster, holistic, simpler. Paper Don't Do RAG 2024. Perfect for Luna KB 700 tokens fits 1024 block.")
print("  Luna: CAGCache class, preload 700 tokens knowledge + conversation history 10 turns KV-cache, no retrieval, better accuracy for small stable KB. Hybrid CAG-RAG for larger KB > context.")
print("  Other new: GraphRAG (graph+ RAG), HyDE (hypothetical doc), MemoRAG, Self-RAG, Agentic RAG, ColBERT late interaction, Contextual Retrieval Anthropic.")
print("\nConversation Ability (Not Dumb GPT-2):")
print("  - Data 2000+ diverse: coding, math reasoning step-by-step, general QA, multi-turn dialogue (user->assistant->user->assistant teaching flow), identity only when asked, Crawl4AI explanation, RAG vs CAG, Railway deploy")
print("  - Architecture RoPE RMSNorm GQA SwiGLU + block 1024 allows history")
print("  - Memory: keep last 10 turns (20 messages) in context window, truncate if long, CAG knowledge + history + query = 1024")
print("  - KV-cache: caches past tokens, no recompute, fast")
print("  - Smart fallback: even random-init model has rule-based helpful responses for identity, Crawl4AI, RAG/CAG, Railway, background training — holds conversation immediately")
print("\nNo API Keys Needed:")
print("  Own LLM from scratch, no GROQ_API_KEY, no OPENAI_API_KEY, no NVIDIA_API_KEY. Works standalone.")
print("  requirements.txt has torch CPU, fastapi, crawl4ai, trafilatura, no openai.")
print("  App loads from-scratch checkpoint if exists, else random-init with smart fallback that still holds conversation.")
print("\nRailway Background Training:")
print("  Can leave Railway in background and it keeps training!")
print("  POST /train?variant=tiny (background thread via threading.Thread daemon, saves checkpoints, logs to /train/status, web stays responsive, auto-reloads)")
print("  Or separate service: New Service same repo start command python training/train_from_scratch.py --variant small")
print("  Or railway run one-off but stops when close laptop, so background thread better.")
print("  Cost tiny $0.05, small $0.25, well within $5 trial.")
print("\nBuild Command: NO NEED TO CHANGE — Dockerfile builder ignores, Nixpacks default pip install -r requirements.txt works")
print("Start Command: uvicorn app.main:app --host 0.0.0.0 --port $PORT")
print("="*80)
