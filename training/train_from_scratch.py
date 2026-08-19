"""
Luna Light 1 — TRAIN FROM SCRATCH v2 Smart
FROM SCRATCH, No API Keys, Crawl4AI + trafilatura, CAG better than RAG, conversational, background friendly.

Steps (how real LLMs trained):
1. Crawl with Crawl4AI (LLM-ready markdown, async browser pool) + trafilatura (SOTA FineWeb)
   - LunaCrawler + Crawl4AIAdapter: fetch normalize extract dedup quality filter manifest
2. Clean + merge into luna_corpus.txt
3. Train BPE tokenizer FROM SCRATCH
4. Tokenize to pretrain.bin
5. Build SFT dataset 2000+ diverse smart examples (not moonlight heavy, conversational multi-turn)
6. Pretrain LunaGPT v2 smart (RoPE RMSNorm GQA SwiGLU KV-cache) from scratch
7. Finetune SFT for helpful chatbot (identity only when asked)
8. Evaluate with CAG cache

Railway background: this script can run as background thread via app/main.py POST /train, web stays responsive.

Usage:
- Full tiny fast: python training/train_from_scratch.py --variant tiny --crawl-limit 15 --tokenizer char --skip-crawl
- Smart chat: python training/train_from_scratch.py --variant chat --crawl-limit 20 --tokenizer bpe
- Only pretrain: --only pretrain
"""

import os
import argparse
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from luna_core.config import get_config
from luna_core.crawler.crawler import crawl_for_luna, DEFAULT_SEEDS
from luna_core.dataset import create_luna_corpus, tokenize_corpus, build_sft_dataset, PretrainDataset, SFTDataset
from luna_core.tokenizer import CharTokenizer, BPETokenizer
from luna_core.model import LunaGPT
from luna_core.trainer import Trainer, SFTTrainer
import torch
import json

def step_crawl(limit):
    print("\n=== STEP 1: CRAWLING WEB DATA (Crawl4AI + Trafilatura) ===")
    print("Crawl4AI: pip install -U crawl4ai && crawl4ai-setup, AsyncWebCrawler returns markdown LLM-ready")
    print("Trafilatura: SOTA extraction used by FineWeb 15T tokens")
    docs_total = 0

    # Try Crawl4AI first (as requested github.com/unclecode/crawl4AI)
    try:
        from luna_core.crawler.crawl4ai_adapter import crawl_with_crawl4ai, DEFAULT_CRAWL4AI_SEEDS
        print(f"Trying Crawl4AI crawl {limit} pages from {DEFAULT_CRAWL4AI_SEEDS[:3]}")
        docs = crawl_with_crawl4ai(DEFAULT_CRAWL4AI_SEEDS[:3], limit=limit, output="training_data/crawl4ai.jsonl")
        print(f"Crawl4AI got {len(docs)} docs")
        docs_total += len(docs)
    except Exception as e:
        print(f"Crawl4AI failed (not installed or no browser): {e}")

    # Try trafilatura crawler
    try:
        print(f"Trying Trafilatura crawler {limit} pages")
        docs = crawl_for_luna(limit=limit, seeds=DEFAULT_SEEDS[:3])
        print(f"Trafilatura got {len(docs)} docs")
        docs_total += len(docs)
    except Exception as e:
        print(f"Trafilatura crawl failed: {e}")

    if docs_total == 0:
        print("Creating dummy corpus (sandbox blocked crawling)")
        os.makedirs("training_data", exist_ok=True)
        dummy = [{"url":"dummy","title":"Luna","text":("Luna Light 1 helpful chatbot from scratch. Python FastAPI Railway deployment. Crawl4AI and trafilatura data pipeline CAG vs RAG. " * 100),"text_len":1000,"hash":"dummy"}]*5
        with open("training_data/crawled.jsonl","w",encoding="utf-8") as f:
            for d in dummy:
                f.write(json.dumps(d)+"\n")
        print("Dummy created")

def step_corpus():
    print("\n=== STEP 2: BUILDING CORPUS (Merge crawled synthetic) ===")
    corpus = create_luna_corpus()
    return corpus

def step_tokenizer(variant, tokenizer_type="bpe"):
    print(f"\n=== STEP 3: TRAINING TOKENIZER FROM SCRATCH ({tokenizer_type}) variant {variant} ===")
    cfg = get_config(variant)
    corpus_path = "training_data/luna_corpus.txt"
    if not os.path.exists(corpus_path):
        print("Corpus missing, building")
        step_corpus()

    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    if tokenizer_type == "char":
        tok = CharTokenizer(text[:20000] if len(text) > 20000 else text)
        tok.save("training_data/tokenizer_char.pkl")
        print(f"Char tokenizer vocab {tok.vocab_size}")
        return tok
    else:
        subset = text[:200000] if variant in ["tiny","small"] else text[:400000]
        print(f"Training BPE on {len(subset)} chars target vocab {cfg.vocab_size}")
        tok = BPETokenizer(vocab_size=cfg.vocab_size)
        tok.train(subset, vocab_size=cfg.vocab_size, verbose=False)
        tok.save("training_data/tokenizer_bpe")
        return tok

def step_tokenize_bin(tokenizer):
    print("\n=== STEP 4: TOKENIZING CORPUS INTO BIN ===")
    with open("training_data/luna_corpus.txt", "r", encoding="utf-8") as f:
        corpus = f.read()
    n = tokenize_corpus(corpus, tokenizer, "training_data/pretrain.bin")
    return n

def step_sft():
    print("\n=== STEP 5: BUILDING SFT DATASET SMART 2000 examples ===")
    from training.dataset.generate_dataset import generate_synthetic, save_jsonl
    data = generate_synthetic(2000)
    save_jsonl(data, "training_data/sft.jsonl")
    print(f"SFT {len(data)} examples — conversational, not moonlight heavy, identity only when asked")

def step_pretrain(variant, tokenizer):
    print(f"\n=== STEP 6: PRETRAINING LunaGPT v2 Smart FROM SCRATCH variant={variant} ===")
    cfg = get_config(variant)
    print(f"Config: {cfg.name} L={cfg.n_layer} H={cfg.n_head} KV_H={cfg.n_kv_head} Embd={cfg.n_embd} Vocab={cfg.vocab_size} Block={cfg.block_size} RoPE={cfg.use_rope} GQA={cfg.n_kv_head!=cfg.n_head}")
    p = cfg.estimate_params()
    print(f"Params tied: {p['total_tied']:,} ({p['total_tied_M']:.2f}M)")

    train_ds = PretrainDataset("training_data/pretrain.bin", cfg.block_size)
    val_ds = PretrainDataset("training_data/pretrain.bin", cfg.block_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = LunaGPT(cfg)
    trainer = Trainer(cfg, model, train_ds, val_ds, device)
    ckpt = trainer.train(output_dir=f"training_data/checkpoints/pretrain/{variant}")
    return ckpt, cfg

def step_finetune(variant, tokenizer, pretrain_ckpt):
    print(f"\n=== STEP 7: FINETUNING SFT FOR HELPFUL CHATBOT (not moonlight heavy) ===")
    cfg = get_config(variant)

    sft_path = "training_data/sft.jsonl"
    if not os.path.exists(sft_path):
        step_sft()

    train_ds = SFTDataset(sft_path, tokenizer, cfg.block_size)
    val_ds = train_ds

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LunaGPT(cfg)

    if pretrain_ckpt and os.path.exists(pretrain_ckpt):
        print(f"Loading pretrained {pretrain_ckpt}")
        ckpt = torch.load(pretrain_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])

    orig_max = cfg.max_iters
    cfg.max_iters = cfg.ft_max_iters

    from luna_core.trainer import SFTTrainer
    trainer = SFTTrainer(cfg, model, train_ds, val_ds, device)
    final = trainer.train(output_dir=f"training_data/checkpoints/sft/{variant}")

    cfg.max_iters = orig_max
    return final

def step_evaluate(variant, tokenizer, checkpoint):
    print(f"\n=== STEP 8: EVALUATION & GENERATION WITH CAG ===")
    cfg = get_config(variant)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LunaGPT(cfg)
    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded {checkpoint}")
    model.to(device)
    model.eval()

    # Test prompts — conversational, not moonlight heavy, identity only when asked
    prompts = [
        "Who are you?",
        "What AI model are you?",
        "Explain what Crawl4AI does",
        "What is better than RAG? Explain CAG",
        "Write a FastAPI endpoint for chat",
        "Can I leave Railway training in background?",
        "Help me learn Python",
    ]

    # Build CAG cache for smarter generation
    try:
        from luna_core.cag import build_default_cag
        cag = build_default_cag(tokenizer)
        # For evaluation we just prepend knowledge
        cag_prompt = cag.get_system_cag_prompt("You are a helpful AI assistant.")
    except Exception as e:
        print(f"CAG build failed {e}")
        cag_prompt = "You are a helpful AI assistant."

    with torch.no_grad():
        for p in prompts:
            full_prompt = f"<|im_start|>system\n{cag_prompt}<|im_end|>\n<|im_start|>user\n{p}\n<|im_end|>\n<|im_start|>assistant\n"
            ids = tokenizer.encode(full_prompt)
            if len(ids) > cfg.block_size - 50:
                ids = ids[-(cfg.block_size-50):]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(x, max_new_tokens=100, temperature=0.8, top_k=50, top_p=0.9, use_cache=True)
            gen = out[0].tolist()[len(ids):]
            text = tokenizer.decode(gen).split("<|im_end|>")[0]
            print(f"\nQ: {p}\nA: {text[:500]}\n{'-'*60}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Luna Light 1 Train FROM SCRATCH v2 Smart")
    parser.add_argument("--variant", choices=["tiny","small","chat","medium"], default="tiny", help="Model size, tiny for Railway <10 min, chat best conversational")
    parser.add_argument("--crawl-limit", type=int, default=15, help="Pages to crawl with Crawl4AI+trafilatura")
    parser.add_argument("--tokenizer", choices=["bpe","char"], default="bpe", help="Tokenizer type char fastest, bpe smarter")
    parser.add_argument("--only", choices=["crawl","corpus","tokenizer","bin","sft","pretrain","finetune","eval","none"], default="none")
    parser.add_argument("--skip-crawl", action="store_true")
    args = parser.parse_args()

    os.makedirs("training_data", exist_ok=True)
    os.makedirs(f"training_data/checkpoints/pretrain/{args.variant}", exist_ok=True)
    os.makedirs(f"training_data/checkpoints/sft/{args.variant}", exist_ok=True)

    if args.only in ["none","crawl"]:
        if not args.skip_crawl:
            step_crawl(args.crawl_limit)
        if args.only == "crawl":
            return

    if args.only in ["none","corpus"]:
        step_corpus()
        if args.only == "corpus":
            return

    if args.only in ["none","tokenizer"]:
        tok = step_tokenizer(args.variant, tokenizer_type=args.tokenizer)
        if args.only == "tokenizer":
            return
    else:
        # Load existing
        try:
            if args.tokenizer == "char":
                tok = CharTokenizer.load("training_data/tokenizer_char.pkl")
            else:
                tok = BPETokenizer.load("training_data/tokenizer_bpe")
        except:
            tok = step_tokenizer(args.variant, tokenizer_type=args.tokenizer)

    if args.only in ["none","bin"]:
        step_tokenize_bin(tok)
        if args.only == "bin":
            return

    if args.only in ["none","sft"]:
        step_sft()
        if args.only == "sft":
            return

    pretrain_ckpt = None
    if args.only in ["none","pretrain"]:
        pretrain_ckpt, cfg = step_pretrain(args.variant, tok)
        if args.only == "pretrain":
            return
    else:
        import glob
        ckpts = glob.glob(f"training_data/checkpoints/pretrain/{args.variant}/*.pt") + glob.glob("training_data/checkpoints/pretrain/*.pt")
        if ckpts:
            pretrain_ckpt = sorted(ckpts)[-1]

    if args.only in ["none","finetune"]:
        sft_ckpt = step_finetune(args.variant, tok, pretrain_ckpt)
        if args.only == "finetune":
            return
    else:
        sft_ckpt = pretrain_ckpt

    step_evaluate(args.variant, tok, sft_ckpt if 'sft_ckpt' in locals() else pretrain_ckpt)

    print("\n=== TRAINING PIPELINE COMPLETE v2 Smart ===")
    print("No API keys needed, own LLM from scratch, Crawl4AI + trafilatura data, CAG > RAG, conversational")
    print("To deploy: uvicorn app.main:app --host 0.0.0.0 --port $PORT")
    print("To train in background on Railway: POST /train?variant=tiny")

if __name__ == "__main__":
    main()
