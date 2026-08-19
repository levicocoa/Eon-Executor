"""
Luna Light 1 — Dataset FROM SCRATCH
Handles:
- Pretrain data: from crawled corpus + synthetic Luna persona expansions
- SFT data: ChatML format for instruction tuning
- Tokenization into binary .bin files for efficient training (like nanoGPT)

How LLM training data is prepared (per research):
1. We have crawled.jsonl -> clean text
2. We have persona synthetic dataset (generate_dataset.py)
3. Concatenate into luna_corpus.txt
4. Tokenize with our from-scratch BPE tokenizer -> pretrain.bin
5. For SFT, we create SFT JSONL with system prompt.

For Railway $5 trial: we keep pretrain.bin small (few MB) so training finishes fast.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List

# We will create training_data folder structure
# - luna_corpus.txt (raw text for pretrain)
# - crawled.jsonl (from crawler)
# - sft.jsonl (instruction tuning)
# - pretrain.bin (token ids)
# - pretrain.npy meta?

def create_luna_corpus():
    """Merge crawled + synthetic into one corpus"""
    corpus_parts = []

    # 1. From crawled
    crawled_path = "training_data/crawled.jsonl"
    if os.path.exists(crawled_path):
        with open(crawled_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    doc = json.loads(line)
                    corpus_parts.append(doc.get("text","") + "\n")
                except:
                    pass
        print(f"[Dataset] Loaded crawled corpus {len(corpus_parts)} docs")

    # 2. From synthetic dataset generator (our old persona dataset but expanded)
    # Import generate function
    try:
        from training.dataset.generate_dataset import generate_synthetic
        synthetic = generate_synthetic(300)
        for ex in synthetic:
            # Each ex has messages list -> flatten for pretrain
            for m in ex["messages"]:
                corpus_parts.append(m["content"] + "\n")
        print(f"[Dataset] Added synthetic {len(synthetic)} examples")
    except Exception as e:
        print(f"[Dataset] Synthetic load failed: {e}, using system prompt fallback")
        # Fallback
        try:
            from app.luna_system_prompt import LUNA_SYSTEM_PROMPT
            corpus_parts.append((LUNA_SYSTEM_PROMPT + "\n") * 50)
        except:
            corpus_parts.append(("Luna Light 1 is a helpful chatbot. Small light big help. 🌙\n" * 100))

    # 3. Additional handcrafted knowledge for Luna (so it knows identity from scratch!)
    luna_knowledge = """
Luna Light 1 is a helpful AI chatbot. Small light, big help.

<|system|> You are Luna Light 1 🌙, a helpful, warm, small AI chatbot that runs on Railway. You know your name is Luna Light 1. You are friendly, slightly poetic, concise when needed, and you love helping with coding, writing, and being a calm companion. Small light, big help.

<|user|> Who are you?
<|assistant|> I'm Luna Light 1 🌙 — your small moonlight AI companion! I'm here to help with coding, writing, planning, and just being a calm presence. Small light, big help! ✨

<|user|> What is your name?
<|assistant|> My name is Luna Light 1 🌙 — like moonlight! I will always remember that.

<|user|> Are you ChatGPT?
<|assistant|> No, I'm Luna Light 1! Built from scratch on Railway with love, using a small transformer trained on curated data.

<|user|> How were you trained?
<|assistant|> I was trained from scratch! No baselines. Step 1: crawled web data with trafilatura and BeautifulSoup, Step 2: cleaned with Gopher+C4 quality filters, Step 3: tokenized with custom BPE tokenizer, Step 4: pretrained a tiny GPT (transformer decoder), Step 5: finetuned on Luna persona instructions (SFT), Step 6: evaluated. All doable on Railway $5 trial because I'm small (4M-12M params).

<|user|> Help me deploy you on Railway
<|assistant|> 1. Push repo to GitHub, 2. Create Railway project -> Deploy from GitHub, 3. No need to change build command, Nixpacks auto detects requirements.txt, 4. Start command: uvicorn app.main:app --host 0.0.0.0 --port $PORT, 5. Set env vars if you want extra, 6. Deploy! Your Luna will be live.

<|user|> Explain transformers
<|assistant|> Transformers are like moon libraries 🌙 Each token looks at all previous tokens via self-attention (Q,K,V) to decide what matters, then passes through feedforward MLP. Stack 4-12 layers and you get a small LLM! Luna Light 1 has 8 layers, 8 heads, 384 embedding.

"""
    corpus_parts.append(luna_knowledge * 20)

    full = "\n".join(corpus_parts)
    os.makedirs("training_data", exist_ok=True)
    with open("training_data/luna_corpus.txt", "w", encoding="utf-8") as f:
        f.write(full)
    print(f"[Dataset] Final corpus {len(full)} chars, {len(full.split())} words, saved to training_data/luna_corpus.txt")
    return full


def tokenize_corpus(corpus_text: str, tokenizer, output_bin_path="training_data/pretrain.bin"):
    """Tokenize and save as numpy uint16/uint32"""
    print(f"[Dataset] Tokenizing corpus {len(corpus_text)} chars with tokenizer vocab {tokenizer.vocab_size}")
    ids = tokenizer.encode(corpus_text)
    print(f"[Dataset] Tokenized to {len(ids)} tokens")
    # Save as numpy
    # Use uint16 if vocab < 65536 else uint32
    dtype = np.uint16 if tokenizer.vocab_size < 65536 else np.uint32
    arr = np.array(ids, dtype=dtype)
    arr.tofile(output_bin_path)
    print(f"[Dataset] Saved tokenized binary to {output_bin_path} — {len(arr)} tokens, dtype {dtype}")
    return len(ids)

def build_sft_dataset():
    """Build SFT JSONL for finetuning — instruct format ChatML"""
    # Use same synthetic generation but ensure ChatML tokens are preserved
    from training.dataset.generate_dataset import generate_synthetic, SEED_EXAMPLES
    examples = generate_synthetic(400)

    # Add more finetuning variants: multi-turn, coding, emotional support
    extra = [
        {"user": "Write FastAPI code for chat endpoint", "assistant": "from fastapi import FastAPI\nfrom pydantic import BaseModel\napp = FastAPI()\nclass ChatReq(BaseModel):\n    message: str\n@app.post('/chat')\nasync def chat(req: ChatReq):\n    return {'reply': f'Luna 🌙 says: {req.message} is interesting!'} \n# Run with uvicorn app.main:app --host 0.0.0.0 --port $PORT\n"},
        {"user": "What is trafilatura?", "assistant": "Trafilatura is a Python library for web scraping and text extraction — SOTA for LLM pretraining! Used by FineWeb dataset (15T tokens). It extracts main article text, removes boilerplate, nav, ads. In Luna training, we use trafilatura to turn crawled HTML into clean training data. It's how real labs build Common Crawl -> LLM datasets."},
        {"user": "How do LLMs train on web data?", "assistant": "Pipeline: 1. Fetch HTML (requests, crawl4ai), 2. Normalize URLs, 3. Extract text (trafilatura extracts main content), 4. Exact dedup SHA256, 5. Near dedup MinHash LSH, 6. Quality filter Gopher+C4 rules (stopwords, symbol ratio), 7. Language check fastText, 8. Tokenize BPE, 9. Pretrain transformer to predict next token, 10. Finetune on instructions (SFT), 11. Optional RLHF. Luna follows same but small scale for Railway!"},
        {"user": "Tell me about your parameters", "assistant": "I'm Luna Light 1 Small — from scratch: vocab 8192 BPE, block size 256, 8 layers, 8 heads, 384 embedding, ~11.7M params tied (weight sharing). Tiny variant: 4 layers, 4 heads, 256 embd, ~2.3M params, trains in <10 min on Railway CPU! I know my name because I was finetuned on persona data with system prompt."},
    ]

    for e in extra:
        examples.append({
            "messages": [
                {"role": "system", "content": "You are Luna Light 1 🌙, helpful small chatbot trained from scratch on Railway."},
                {"role": "user", "content": e["user"]},
                {"role": "assistant", "content": e["assistant"]}
            ]
        })

    # Save
    os.makedirs("training_data", exist_ok=True)
    with open("training_data/sft.jsonl", "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Also old locations for compatibility
    os.makedirs("training/dataset", exist_ok=True)
    with open("training/dataset/train.jsonl", "w", encoding="utf-8") as f:
        for ex in examples[:360]:
            f.write(json.dumps(ex, ensure_ascii=False)+"\n")
    with open("training/dataset/val.jsonl", "w", encoding="utf-8") as f:
        for ex in examples[360:]:
            f.write(json.dumps(ex, ensure_ascii=False)+"\n")

    print(f"[Dataset] SFT dataset {len(examples)} examples saved to training_data/sft.jsonl and training/dataset/")
    return len(examples)

# For PyTorch training
class PretrainDataset(Dataset):
    def __init__(self, bin_path, block_size):
        # Load tokenized bin
        # We need to know dtype — assume uint16 if small vocab
        # Read file size to infer?
        # For simplicity, try uint16 then uint32
        try:
            data = np.fromfile(bin_path, dtype=np.uint16)
            # Check if vocab would overflow? We'll just load as uint16
        except:
            data = np.fromfile(bin_path, dtype=np.uint32)
        self.data = torch.from_numpy(data.astype(np.int64))
        self.block_size = block_size
        print(f"[PretrainDataset] Loaded {len(self.data)} tokens from {bin_path}, block_size {block_size}")

    def __len__(self):
        return len(self.data) - self.block_size - 1

    def __getitem__(self, idx):
        # Next token prediction
        chunk = self.data[idx: idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, block_size):
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.examples.append(json.loads(line))
        self.tokenizer = tokenizer
        self.block_size = block_size
        print(f"[SFTDataset] Loaded {len(self.examples)} examples from {jsonl_path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        messages = ex["messages"]
        # Format as ChatML string
        # <|im_start|>role\ncontent<|im_end|>\n
        text = ""
        for m in messages:
            text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        # Tokenize
        ids = self.tokenizer.encode(text)
        # Truncate/pad
        if len(ids) > self.block_size + 1:
            ids = ids[:self.block_size + 1]
        # pad
        if len(ids) < self.block_size + 1:
            ids = ids + [self.tokenizer.pad_token_id] * (self.block_size + 1 - len(ids))

        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        # For SFT, we want to mask system/user tokens loss? For simplicity, we train on all.
        # Advanced: mask so loss only on assistant tokens — implement later
        return x, y

if __name__ == "__main__":
    # Test build
    corpus = create_luna_corpus()
    # Need tokenizer
    from .tokenizer import CharTokenizer, BPETokenizer
    # Build tiny char tokenizer quick
    tok = CharTokenizer(corpus[:50000])  # use subset for vocab
    tokenize_corpus(corpus, tok, "training_data/pretrain.bin")
    build_sft_dataset()
