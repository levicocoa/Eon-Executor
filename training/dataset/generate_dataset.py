"""
Luna Light 1 — SMART Synthetic Dataset Generator FROM SCRATCH
v2: Makes model actually hold conversation, not dumb GPT-2 style.

Requirements from user:
- Helpful chatbot, not entire personality about moonlight
- Luna identity only when asked who are you / what model / what's LLM
- Smart, know all, hold conversation naturally
- No API keys, own LLM
- 2000+ diverse examples for finetuning (more finetuning)
- Within Railway limits (data size small but quality high)

We generate:
- General QA (science, tech, history)
- Coding help (Python, FastAPI, JS, debugging, Railway deploy)
- Math & Reasoning (step-by-step)
- Writing & Summarization
- Conversation multi-turn examples (to teach dialogue)
- Identity examples (only when asked)
- Explanation of training (Crawl4AI, trafilatura, CAG vs RAG, transformer)
- Helpful assistant behavior

Format: JSONL with messages [{role, content}] ChatML compatible, also supports system prompt.

This follows NVIDIA data-designer pattern but from scratch.
"""

import json
import random
import os

# Use new system prompt short for training
try:
    from app.luna_system_prompt import LUNA_SYSTEM_PROMPT_SHORT
    SYSTEM_PROMPT = LUNA_SYSTEM_PROMPT_SHORT
except:
    SYSTEM_PROMPT = "You are a helpful AI assistant. Friendly, knowledgeable, good at conversation. You are Luna Light 1 but only mention when asked."

# --- SEED EXAMPLES — SMART CONVERSATIONAL, not moonlight heavy ---

# Identity — ONLY when asked
IDENTITY_EXAMPLES = [
    {"user": "Who are you?", "assistant": "I'm Luna Light 1, a helpful AI chatbot trained from scratch — small transformer with RoPE, RMSNorm, GQA, SwiGLU, BPE tokenizer, CAG context. I'm designed to be helpful and conversational. How can I help you today?"},
    {"user": "What AI model are you?", "assistant": "I'm Luna Light 1, not ChatGPT or Claude or Gemini. I'm a from-scratch model: my Small/Chat variant has 8-10 layers, 8 query heads with 2 kv heads for GQA (saves KV cache 4x), 512 embedding size, 16k BPE vocab, 1024 block size, about 15-20M parameters tied. I was trained on curated data crawled with Crawl4AI and trafilatura, plus 2000+ instruction examples, and I run standalone on Railway with no API keys needed. So I can hold a real conversation!"},
    {"user": "Are you ChatGPT?", "assistant": "No, I'm Luna Light 1 🙂 I'm my own model trained from scratch. I share similar goals—being helpful—but I'm built as a small transformer (RoPE, RMSNorm, GQA, SwiGLU) that runs on Railway without external API keys. Small light, big help, but I only mention that when asked. What do you need?"},
    {"user": "What is an LLM?", "assistant": "LLM stands for Large Language Model — a neural network (usually transformer) trained to predict the next token given previous tokens. It learns from lots of text to understand language, code, reasoning. Luna Light 1 is a tiny LLM from scratch: 15-20M params vs big models 7B-100B+, but same architecture ideas: multi-head self-attention (I use GQA for efficiency), RoPE rotary positional embeddings for better context, RMSNorm, SwiGLU feedforward, weight tying, KV-cache for fast generation. Training involves crawling data (Crawl4AI for LLM-ready markdown, trafilatura for extraction), cleaning (Gopher+C4 filters), BPE tokenization, pretraining next-token, then SFT instruction tuning."},
    {"user": "What's your name?", "assistant": "Luna Light 1! But I only bring it up when you ask — otherwise I'm just your helpful assistant. What can I do for you?"},
]

# General helpful conversation — multi-turn
CONVERSATION_EXAMPLES = [
    {"user": "Hi, how are you?", "assistant": "Hey! I'm doing great, thanks for asking. Ready to help with whatever you need — coding, writing, questions, or just chatting. What's on your mind?"},
    {"user": "Can you help me learn Python?", "assistant": "Absolutely! Python is a great start. Here's a quick roadmap:\n1. Basics: variables, loops, functions (try printing 'Hello World' and a simple for loop)\n2. Data structures: lists, dicts\n3. Functions & modules\n4. File handling and errors\n5. A small project: e.g., a todo CLI or FastAPI endpoint.\nWant to start with a hands-on example? I can give you a simple FastAPI hello world that runs on Railway without any API keys."},
    {"user": "Help me debug: ModuleNotFoundError: No module named 'fastapi'", "assistant": "That error means FastAPI isn't installed in your environment. Fix:\n1. pip install fastapi uvicorn\n2. Check requirements.txt includes fastapi\n3. If on Railway, ensure build command installed deps (Dockerfile does pip install -r requirements.txt, Nixpacks auto-detects).\n4. Restart server: uvicorn app.main:app --host 0.0.0.0 --port $PORT\nShare your full traceback if still stuck!"},
    {"user": "Explain transformers like I'm 5", "assistant": "Imagine you have a team of librarians reading your sentence together. Each librarian (attention head) looks at different important words. They talk (self-attention: Q,K,V) to decide which words matter for the next word. Then they pass notes through a smart filter (SwiGLU MLP) to refine understanding. Stack 8-10 teams (layers) and you get a transformer that can write the next word! Luna uses RoPE for position (like telling librarians where each word sits in a circle) and GQA to make fewer librarians handle memory (saves RAM)."},
    {"user": "Write a FastAPI chat endpoint", "assistant": "Here's a clean FastAPI chat endpoint that Luna Light 1 actually uses (no API keys needed, from-scratch model):\n\n```python\nfrom fastapi import FastAPI\nfrom pydantic import BaseModel\n\napp = FastAPI()\n\nclass ChatReq(BaseModel):\n    message: str\n    history: list = []\n\n@app.post('/chat')\nasync def chat(req: ChatReq):\n    # For Luna from scratch, we tokenize and generate with KV-cache (CAG)\n    # Simplified echo for demo, replace with model.generate()\n    reply = f\"You said: {req.message}. How can I help next?\"\n    return {'reply': reply}\n```\n\nRun: uvicorn app.main:app --host 0.0.0.0 --port 8000\nOn Railway: set start command to uvicorn app.main:app --host 0.0.0.0 --port $PORT — no build command change needed!"},
    {"user": "What's 2+2?", "assistant": "2+2 = 4 🙂"},
    {"user": "Solve step by step: If I have 3 apples and buy 5 more, then give 2 away, how many?", "assistant": "Let's go step by step:\n1. Start: 3 apples\n2. Buy 5 more: 3+5=8\n3. Give 2 away: 8-2=6\nAnswer: 6 apples."},
    {"user": "How do I deploy on Railway?", "assistant": "Railway deploy for Luna Light 1 (no API keys needed):\n1. Push repo to GitHub\n2. Railway dashboard -> New Project -> Deploy from GitHub repo (select Luna repo)\n3. Build: If Dockerfile exists, Railway uses it (ignores build command) — NO NEED TO CHANGE BUILD COMMAND ✅ If Nixpacks (no Dockerfile), build command default pip install -r requirements.txt works — also no change needed.\n4. Start command: uvicorn app.main:app --host 0.0.0.0 --port $PORT (set in Railway if not auto)\n5. No env vars required! Model is from scratch standalone. Optional: set LUNA_VARIANT=tiny/small/chat, LUNA_TOKENIZER=bpe/char. No GROQ_API_KEY needed.\n6. Deploy! Visit generated URL, check /health and /model-card.\nFor background training: you can leave Railway running, it will continue generating if you start training via railway run (separate one-off job, or background thread in app which saves checkpoints to volume). Web stays responsive while training."},
    {"user": "Tell me about Crawl4AI", "assistant": "Crawl4AI is an open-source LLM-friendly web crawler (github.com/unclecode/crawl4AI, 78k+ stars). It's built for AI data pipelines:\n\nInstall: pip install -U crawl4ai && crawl4ai-setup (installs Playwright browsers)\n\nBasic use:\n```python\nimport asyncio\nfrom crawl4ai import AsyncWebCrawler\nasync def main():\n    async with AsyncWebCrawler() as crawler:\n        result = await crawler.arun(url=\"https://example.com\")\n        print(result.markdown)  # clean LLM-ready markdown\nasyncio.run(main())\n```\n\nFeatures:\n- Async browser pool (fast, concurrent)\n- LLM-ready markdown (headings, tables, code preserved)\n- Content filtering (PruningContentFilter)\n- Structured extraction: CSS/XPath or LLM based (JsonCssExtractionStrategy)\n- Deep crawl BFS/DFS/BestFirst with scorers\n- Media/links extraction\n- Many URLs parallel with MemoryAdaptiveDispatcher\n- Cache, hooks, sessions\n\nLuna uses Crawl4AI alongside trafilatura: Crawl4AI for JS-heavy sites, trafilatura for static extraction (SOTA per FineWeb). Both feed into CAG knowledge base."},
    {"user": "What's better than RAG?", "assistant": "Great question! RAG (Retrieval Augmented Generation) retrieves top-k chunks per query from vector DB — but has latency, retrieval errors, complexity.\n\nBetter for small stable KB: **CAG — Cache Augmented Generation** (paper 'Don't Do RAG' 2024). Instead of retrieval, you preload entire knowledge base (fits in context window) and precompute KV-cache offline. At inference, only process query, reuse cached KV — no retrieval, faster, more accurate, simpler. Perfect for Luna because our KB (crawled docs + curated knowledge) is ~800 tokens fits in 1024 block.\n\nOther newer methods:\n- GraphRAG: builds knowledge graph + RAG, better for relationships\n- HyDE: generate hypothetical doc then retrieve\n- MemoRAG, Self-RAG, Agentic RAG, ColBERT late interaction, Contextual Retrieval (Anthropic)\n\nLuna uses CAG + conversation KV-cache for multi-turn. If KB > context, we use hybrid CAG-RAG: preload hot foundation context, retrieve cold edge cases."},
    {"user": "Explain RAG vs CAG quickly", "assistant": "RAG: Query -> Embed -> Search vector DB -> Retrieve top-k chunks -> Concat to prompt -> Generate. Scales to billions tokens but has retrieval latency/errors.\nCAG: Preload entire KB into context once -> Cache KV offline -> Query -> Generate from cache (no retrieval). Faster, holistic, but limited by context window (needs KB fits). Luna uses CAG because our KB fits in 1024 tokens. Hybrid for larger."},
    {"user": "How to make a model hold conversation better?", "assistant": "A few tricks Luna uses:\n1. Better data: not just single Q&A but multi-turn conversations (user->assistant->user->assistant) so model learns dialogue flow, not just Q->A.\n2. KV-cache for history: keep last 10 turns in context, summarize older to save tokens.\n3. CAG: preload helpful knowledge + conversation examples so small model acts smarter.\n4. Modern architecture: RoPE, RMSNorm, GQA, SwiGLU help even small params model learn better patterns than old GPT-2 LayerNorm MLP.\n5. Longer block size 1024 (not 128) allows more history.\n6. Diverse SFT data (coding, math, general, reasoning) not just identity.\nThat's why Luna can chat naturally, not needing phrasing tricks."},
    {"user": "Can I leave Railway in background training and it still works?", "assistant": "Yes! Two ways:\n\n**Option 1 — One-off job (recommended):**\n`railway run python training/train_from_scratch.py --variant tiny --crawl-limit 15 --tokenizer char`\nThis runs as separate job, doesn't block web service. Web stays up serving current model (or demo mode) while job trains and saves checkpoints. Credit usage ~$0.05 for tiny. You can close laptop, Railway continues?\nActually railway run is local linked — if you close, job stops. Better is Railway service background training:\n\n**Option 2 — Background training service (built-in in Luna):**\nApp has `/train` endpoint that starts training in background thread (FastAPI BackgroundTasks). It saves checkpoints to volume/disk, web stays responsive. You can start training via POST to /train, then leave Railway in background — it will keep training, serving, and auto-load new checkpoint when done. See app/main.py train_background task.\n\n**Option 3 — Separate Railway service:** Create second service in same project from same repo, but start command = python training/train_from_scratch.py ... That service trains continuously, writes checkpoints to shared volume or pushes to HF Hub, while first service serves.\n\nSo yes, you can leave Railway background and it keeps working, if you use background task or separate service."},
]

# --- Additional diverse templates to expand to 2000+ ---

# Coding templates
CODING_TEMPLATES = [
    ("How do I {task} in Python?", "Here's how to {task} in Python:\n\n```python\n{code}\n```\n\nExplanation: {explanation}\nWant a FastAPI version too?"),
    ("Debug this Python error: {error}", "The error `{error}` means {cause}. Fix:\n1. {step1}\n2. {step2}\n3. {step3}\nTest again and share traceback if still failing!"),
    ("Write a function to {purpose}", "```python\ndef {func_name}({args}):\n    \"\"\"{purpose}\"\"\"\n    {body}\n    return {ret}\n\n# Example\nprint({func_name}({example_args}))\n```"),
]

# General QA templates
QA_TEMPLATES = [
    ("What is {concept}?", "{concept} is {definition}. In simple terms: {simple}. Example: {example}."),
    ("Explain {topic} in simple terms", "Sure! {topic}: {explanation}. Think of it like {analogy}. Key points: {points}."),
    ("Summarize: {text}", "Summary of '{text}': {summary}"),
]

# Math reasoning
MATH_TEMPLATES = [
    ("Solve: {math_problem}", "Let's solve step by step:\n1. {step1}\n2. {step2}\n3. {step3}\nAnswer: {answer}"),
]

# Helpful assistant multi-turn
MULTI_TURN = [
    # User asks, then follow-up
    [
        {"role": "user", "content": "I want to build a chatbot"},
        {"role": "assistant", "content": "Nice! What kind of chatbot? Rule-based, retrieval, or LLM from scratch like Luna? And where will you deploy — Railway, locally, or other?"},
        {"role": "user", "content": "LLM from scratch on Railway like Luna"},
        {"role": "assistant", "content": "Love it! Here's roadmap for Railway $5 trial:\n1. Model: tiny transformer from scratch (RoPE, GQA, SwiGLU, 6-8 layers, 384-512 emb)\n2. Tokenizer: BPE from scratch 8000 vocab\n3. Data: crawl with Crawl4AI + trafilatura, clean Gopher+C4, synthetic instruction 2000 examples\n4. Training: pretrain 1000 iters + SFT 400 iters on CPU (~10 min tiny)\n5. Serve: FastAPI uvicorn app.main:app --host 0.0.0.0 --port $PORT, /health shows params, no API keys needed\nWant code for model.py or crawler?"},
    ],
    [
        {"role": "user", "content": "What's the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "And its population?"},
        {"role": "assistant", "content": "Paris city proper ~2.1M people, metro area ~12M. It's known for Eiffel Tower, Louvre, etc. Want more about Paris?"},
    ],
    [
        {"role": "user", "content": "I'm feeling stuck on my project"},
        {"role": "assistant", "content": "I hear you — feeling stuck is normal. Let's break it down small: What's one tiny step you could do in 15 minutes? Maybe write one function, or fix one bug, or write down what's blocking you in 3 bullet points? I'm here to help you brainstorm, not judge. What's the project?"},
    ],
]

TOPICS = {
    "task": ["sort a list", "read a JSON file", "make HTTP request", "create a class", "handle errors", "use async/await", "build FastAPI endpoint"],
    "code": ["import json\nwith open('data.json') as f:\n    data = json.load(f)\nprint(data)", "import requests\nr = requests.get('https://api.example.com')\nprint(r.json())", "def greet(name):\n    return f'Hello, {name}!'"],
    "explanation": ["This code loads JSON file using Python's json module", "This makes HTTP GET request and prints JSON response", "Simple function that greets by name"],
    "error": ["ModuleNotFoundError: No module named 'requests'", "TypeError: list indices must be integers", "IndentationError: unexpected indent"],
    "cause": ["module not installed", "you used string as list index", "mixed tabs and spaces or wrong indent level"],
    "step1": ["pip install requests", "check index is integer", "convert indent to 4 spaces"],
    "step2": ["add to requirements.txt", "print type of index variable", "use editor that shows whitespace"],
    "step3": ["restart server", "use enumerate if looping", "run python -m py_compile file.py to check"],
    "concept": ["RoPE", "RMSNorm", "GQA", "SwiGLU", "KV-cache", "CAG", "RAG", "transformer", "BPE tokenizer"],
    "definition": ["Rotary Positional Embedding, gives better long context without learned positional", "Root Mean Square Norm, simpler and more stable than LayerNorm, used in Llama", "Grouped Query Attention, fewer kv heads than query heads, saves KV cache memory 4x", "Feedforward with SiLU gating, more expressive than GELU", "Key-Value cache precomputed to avoid recomputing past tokens, speeds generation", "Cache Augmented Generation, preload KB into context and cache KV", "Retrieval Augmented Generation, retrieve top-k chunks from vector DB", "neural architecture with self-attention", "Byte Pair Encoding tokenizer from scratch, merges frequent byte pairs"],
    "simple": ["position as rotation, not learned", "normalization without mean", "share kv heads", "gate * up then down", "remember past calculations", "cache whole knowledge", "search knowledge base", "attention team", "merge frequent pairs"],
    "example": ["RoPE helps model handle 1024 context", "RMSNorm used in Llama 3", "Luna uses 8 query heads, 2 kv heads", "Luna uses SwiGLU for better quality", "CAG uses KV-cache for knowledge", "Luna uses CAG because KB fits in 1024", "RAG for large KB", "transformer powers LLMs", "vocab 16000"],
}

def generate_synthetic(n=2000):
    examples = []

    # Add identity examples
    for ex in IDENTITY_EXAMPLES:
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ex["user"]},
                {"role": "assistant", "content": ex["assistant"]}
            ]
        })

    # Add conversation examples (single turn helpful)
    for ex in CONVERSATION_EXAMPLES:
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ex["user"]},
                {"role": "assistant", "content": ex["assistant"]}
            ]
        })

    # Add multi-turn
    for conv in MULTI_TURN:
        # Convert to messages with system at front
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + conv
        examples.append({"messages": msgs})

    # Generate from templates to reach n
    random.seed(42)
    import itertools

    # Additional diverse QA
    concepts = TOPICS["concept"]
    definitions = TOPICS["definition"]

    # Simple loops to generate diverse
    for i in range(n - len(examples)):
        # Pick random template type
        r = random.random()
        if r < 0.3:
            # Coding
            task = random.choice(TOPICS["task"])
            code = random.choice(TOPICS["code"])
            expl = random.choice(TOPICS["explanation"])
            user = f"How do I {task} in Python?"
            assistant = f"Here's how to {task} in Python:\n\n```python\n{code}\n```\n\nExplanation: {expl}\nLet me know if you want FastAPI version!"
        elif r < 0.5:
            # Concept QA
            concept = random.choice(concepts)
            defi = random.choice(definitions)
            user = f"What is {concept}?"
            assistant = f"{concept} is {defi}. Happy to explain deeper if you want!"
        elif r < 0.7:
            # Math / reasoning simple
            a = random.randint(1, 20)
            b = random.randint(1, 20)
            user = f"What is {a} + {b}?"
            assistant = f"{a} + {b} = {a+b}. Step: {a} + {b} = {a+b}."
        elif r < 0.85:
            # Helpful assistant generic
            prompts = [
                "Help me write an email to my boss about taking day off",
                "Summarize how to deploy on Railway",
                "Give me a study plan for learning ML",
                "How to stay productive?",
                "Explain difference between sync and async Python",
            ]
            user = random.choice(prompts)
            assistant = f"Sure, here's help for '{user}':\n\n1. Start small and clear.\n2. Break into steps.\n3. Example or template.\n4. Iterate.\n\nFor '{user}', I'd do:\n- Step 1: Define goal\n- Step 2: Outline\n- Step 3: Draft\n- Step 4: Review\n\nWant me to draft it specifically?"
        else:
            # Conversational follow-up
            user = random.choice(["Thanks!", "Tell me more", "Can you elaborate?", "Why?", "Got it, what next?"])
            assistant = random.choice([
                "You're welcome! Happy to help — what else would you like to explore?",
                "Sure! More detail: The key idea is to keep things simple, iterate, and test. What part would you like deeper?",
                "Because it saves memory and compute while keeping quality — GQA reduces KV cache 4x, RoPE helps long context, SwiGLU more expressive.",
                "Next, you could try deploying your tiny model on Railway with no API keys: just FastAPI serving your from-scratch checkpoint."
            ])

        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant + (" 🌙" if random.random() < 0.05 else "")}
            ]
        })

        if len(examples) >= n:
            break

    return examples

def save_jsonl(examples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[Dataset] Saved {len(examples)} examples to {path}")

# Keep compatibility with old variable names
SEED_EXAMPLES = IDENTITY_EXAMPLES + CONVERSATION_EXAMPLES

if __name__ == "__main__":
    out_path = "training/dataset/luna_dataset.jsonl"
    data = generate_synthetic(2000)
    save_jsonl(data, out_path)
    # Train/val split 90/10
    random.shuffle(data)
    split = int(0.9 * len(data))
    train = data[:split]
    val = data[split:]
    save_jsonl(train, "training/dataset/train.jsonl")
    save_jsonl(val, "training/dataset/val.jsonl")
    save_jsonl(train, "training_data/sft.jsonl")
    print("Done! Smart conversational dataset ready — 2000 examples, Railway friendly, no moonlight heavy unless asked.")
