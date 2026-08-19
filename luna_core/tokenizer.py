"""
Luna Light 1 — Tokenizer FROM SCRATCH
No tiktoken base, no GPT-2 tokenizer reuse for core logic.
We implement:

1. Char-level tokenizer (ultra-simple, works immediately, no training)
2. BPE tokenizer FROM SCRATCH (byte-pair encoding) — trained on our crawled corpus

BPE Training follows Sennrich et al. 2015:
- Start with bytes
- Iteratively merge most frequent pair

This is how real LLMs like GPT build vocab, but we do it tiny (4k-16k merges).

Railway friendly: train BPE in <1 min on 5MB text.
"""

import os
import json
import re
from collections import Counter, defaultdict
from typing import List, Dict
import pickle

class CharTokenizer:
    """Simplest — char level, no training needed. Good for Railway trial."""
    def __init__(self, text_for_vocab=None):
        if text_for_vocab is None:
            # basic ascii + extended
            chars = [chr(i) for i in range(32, 127)] + ["\n", "<|im_start|>", "<|im_end|>", "<|pad|>", "<|unk|>"]
            # deduplicate
            uniq = []
            seen = set()
            for c in chars:
                if c not in seen:
                    uniq.append(c)
                    seen.add(c)
            self.vocab = uniq
        else:
            # Build from text
            chars = sorted(list(set(text_for_vocab)))
            # reserve special tokens
            specials = ["<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>"]
            self.vocab = specials + chars

        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(self.vocab)
        self.pad_token_id = self.stoi.get("<|pad|>", 0)
        self.unk_token_id = self.stoi.get("<|unk|>", 1)

    def encode(self, s: str) -> List[int]:
        ids = []
        i = 0
        # handle special tokens as whole
        # For simplicity, try to match specials first (longest first)
        specials_sorted = sorted([k for k in self.stoi.keys() if k.startswith("<|")], key=len, reverse=True)
        while i < len(s):
            matched = False
            for spec in specials_sorted:
                if s[i:i+len(spec)] == spec:
                    ids.append(self.stoi[spec])
                    i += len(spec)
                    matched = True
                    break
            if not matched:
                ch = s[i]
                ids.append(self.stoi.get(ch, self.unk_token_id))
                i += 1
        return ids

    def decode(self, ids: List[int]) -> str:
        out = ""
        for i in ids:
            token = self.itos.get(i, "<|unk|>")
            # Keep specials as is for debugging, but you might want to hide
            out += token
        return out

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump((self.vocab, self.stoi, self.itos), f)
        print(f"[Tokenizer] Char tokenizer saved to {path} — vocab_size={self.vocab_size}")

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            vocab, stoi, itos = pickle.load(f)
        tok = cls.__new__(cls)
        tok.vocab = vocab
        tok.stoi = stoi
        tok.itos = itos
        tok.vocab_size = len(vocab)
        tok.pad_token_id = stoi.get("<|pad|>", 0)
        tok.unk_token_id = stoi.get("<|unk|>", 1)
        return tok


class BPETokenizer:
    """BPE FROM SCRATCH — trainable."""
    def __init__(self, vocab_size=8192):
        self.vocab_size = vocab_size
        self.merges: Dict[tuple, int] = {}  # (a,b) -> merged id
        self.vocab: Dict[int, bytes] = {}   # id -> bytes token
        self.bpe_ranks: Dict[tuple, int] = {}
        self.special_tokens = ["<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]

    def _get_stats(self, tokens_list: List[List[int]]):
        """Count adjacent pairs"""
        counts = Counter()
        for tokens in tokens_list:
            for pair in zip(tokens, tokens[1:]):
                counts[pair] += 1
        return counts

    def train(self, text: str, vocab_size=None, verbose=True):
        """Train BPE on corpus text"""
        if vocab_size is not None:
            self.vocab_size = vocab_size

        # Initial vocab: 256 bytes + specials
        # Byte-level base
        self.vocab = {i: bytes([i]) for i in range(256)}
        idx = 256
        for st in self.special_tokens:
            self.vocab[idx] = st.encode('utf-8')
            idx += 1

        # Tokenize text into bytes (list of byte ids)
        # We split by words but keep spaces — GPT-style
        # Use regex for word pieces like gpt2
        # Simplified: split into bytes per word
        # For speed, we work on list of tokens as byte ids
        # Pre-tokenize: split text into pieces
        # Using simple whitespace + punctuation aware
        pattern = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+""")
        words = pattern.findall(text)
        # Each word becomes list of byte ids
        tokens_list = []
        for w in words:
            tokens_list.append(list(w.encode('utf-8')))  # byte ids

        # Number of merges needed
        num_merges = self.vocab_size - len(self.vocab)
        print(f"[BPE] Training BPE — base vocab {len(self.vocab)}, target {self.vocab_size}, merges {num_merges}, corpus words {len(tokens_list)}")

        for i in range(num_merges):
            stats = self._get_stats(tokens_list)
            if not stats:
                break
            pair = stats.most_common(1)[0][0]
            # Create new token
            new_id = len(self.vocab)
            # Merge bytes: vocab[pair[0]] + vocab[pair[1]]
            # pair is (byte_id, byte_id) initially, but can be merged ids?
            # We need to handle: tokens are ids that map to vocab byte strings
            # So new vocab entry is concat
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            self.merges[pair] = new_id

            # Merge all occurrences in tokens_list
            new_tokens_list = []
            for tokens in tokens_list:
                new_tokens = []
                j = 0
                while j < len(tokens):
                    if j < len(tokens)-1 and (tokens[j], tokens[j+1]) == pair:
                        new_tokens.append(new_id)
                        j += 2
                    else:
                        new_tokens.append(tokens[j])
                        j += 1
                new_tokens_list.append(new_tokens)
            tokens_list = new_tokens_list

            if verbose and i % 200 == 0:
                print(f"  merge {i}/{num_merges} — pair {pair} -> {new_id} — vocab {self.vocab[new_id]} freq {stats[pair]}")

        # Build ranks for encoding (lower rank = earlier merge = higher priority)
        self.bpe_ranks = {pair: rank for rank, (pair, _) in enumerate(sorted(self.merges.items(), key=lambda x: x[1]))}
        print(f"[BPE] Done — final vocab {len(self.vocab)}")

    def _bpe_encode_word(self, word_bytes: bytes) -> List[int]:
        """Encode a single word (bytes) using merges greedily"""
        # Start as list of byte ids (0-255)
        tokens = list(word_bytes)
        # If word is special token, return its id directly
        # Check specials
        try:
            text = word_bytes.decode('utf-8')
            if text in self.special_tokens:
                # find id
                for id_, b in self.vocab.items():
                    if b.decode('utf-8', errors='ignore') == text:
                        return [id_]
        except:
            pass

        # Iteratively merge
        while len(tokens) >= 2:
            # Find best pair to merge (lowest rank)
            best_pair = None
            best_rank = None
            for pair in zip(tokens, tokens[1:]):
                rank = self.bpe_ranks.get(pair)
                if rank is not None:
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = pair
            if best_pair is None:
                break
            # Merge
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens)-1 and (tokens[i], tokens[i+1]) == best_pair:
                    new_tokens.append(self.merges[best_pair])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def encode(self, text: str) -> List[int]:
        # Handle specials by splitting
        # For simplicity, use same regex
        pattern = re.compile(r"""<\|[^|]+\|>|'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+""")
        pieces = pattern.findall(text)
        ids = []
        for piece in pieces:
            ids.extend(self._bpe_encode_word(piece.encode('utf-8', errors='ignore')))
        return ids

    def decode(self, ids: List[int]) -> str:
        b = b"".join(self.vocab.get(i, b"") for i in ids)
        # Decode, handling specials
        try:
            return b.decode('utf-8', errors='replace')
        except:
            return ""

    def save(self, path_prefix):
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        # Save vocab and merges as json + pkl
        with open(path_prefix + ".json", "w", encoding="utf-8") as f:
            # Convert vocab bytes to string for json (base64 or repr)
            vocab_str = {str(k): v.decode('utf-8', errors='replace') if isinstance(v, bytes) else str(v) for k, v in self.vocab.items()}
            json.dump({"vocab": vocab_str, "merges": [(a,b,mid) for (a,b),mid in self.merges.items()], "special": self.special_tokens}, f, ensure_ascii=False, indent=2)
        with open(path_prefix + ".pkl", "wb") as f:
            pickle.dump((self.vocab, self.merges, self.bpe_ranks, self.special_tokens), f)
        print(f"[BPE] Saved tokenizer to {path_prefix}.json & .pkl — vocab_size {len(self.vocab)}")

    @classmethod
    def load(cls, path_prefix):
        with open(path_prefix + ".pkl", "rb") as f:
            vocab, merges, bpe_ranks, specials = pickle.load(f)
        tok = cls.__new__(cls)
        tok.vocab = vocab
        tok.merges = merges
        tok.bpe_ranks = bpe_ranks
        tok.special_tokens = specials
        tok.vocab_size = len(vocab)
        return tok


def build_tokenizer_from_data(data_path="training_data/luna_corpus.txt", vocab_size=8192, tokenizer_type="bpe"):
    """Utility: build tokenizer from a text file"""
    if not os.path.exists(data_path):
        print(f"[Tokenizer] Data not found at {data_path}, using dummy Luna corpus")
        # Create dummy corpus from system prompt expansion
        from app.luna_system_prompt import LUNA_SYSTEM_PROMPT
        dummy = (LUNA_SYSTEM_PROMPT + "\n") * 100 + open("training/dataset/generate_dataset.py", "r", encoding="utf-8").read()[:20000]
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        with open(data_path, "w", encoding="utf-8") as f:
            f.write(dummy)
        text = dummy
    else:
        with open(data_path, "r", encoding="utf-8") as f:
            text = f.read()

    print(f"[Tokenizer] Corpus length {len(text)} chars")

    if tokenizer_type == "char":
        tok = CharTokenizer(text)
        tok.save("training_data/tokenizer_char.pkl")
        return tok
    else:
        tok = BPETokenizer(vocab_size=vocab_size)
        tok.train(text, vocab_size=vocab_size)
        tok.save("training_data/tokenizer_bpe")
        return tok

if __name__ == "__main__":
    # Quick test
    print("=== Testing CharTokenizer ===")
    ct = CharTokenizer("hello world Luna Light 1")
    print(ct.encode("Hello 🌙 Luna"))
    print(ct.decode(ct.encode("Hello Luna")))

    print("\n=== Testing BPE ===")
    sample_text = "Hello world! Hello Luna Light 1 🌙 This is Luna, small light big help. " * 50
    bpe = BPETokenizer(vocab_size=500)
    bpe.train(sample_text, verbose=False)
    ids = bpe.encode("Hello Luna Light 1")
    print(f"Encoded: {ids}")
    print(f"Decoded: {bpe.decode(ids)}")
