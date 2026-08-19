"""
Luna Light 1 — FROM SCRATCH CONFIG v2 Smart (Railway-friendly, no API keys)
Modern architecture: RoPE, RMSNorm, GQA, SwiGLU, KV-cache

Tuned for Railway $5 trial: tiny trains <10 min, small 30-60 min, chat best conversational still fits 512MB.

Param counts calculated with SwiGLU 12*emb^2 per block, GQA saves.
"""

from dataclasses import dataclass, asdict

@dataclass
class LunaConfig:
    name: str = "Luna Light 1"
    version: str = "2.0-scratch-smart"
    description: str = "Helpful chatbot from scratch, smart, CAG > RAG, no API keys"

    vocab_size: int = 8000
    tokenizer_type: str = "bpe"

    block_size: int = 1024
    n_layer: int = 8
    n_head: int = 8
    n_kv_head: int = 2
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    use_rope: bool = True
    use_rmsnorm: bool = True
    rope_theta: float = 10000.0

    batch_size: int = 8
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-4
    min_lr: float = 5e-5
    max_iters: int = 3000
    warmup_iters: int = 300
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    ft_max_iters: int = 800
    ft_learning_rate: float = 3e-4

    pretrain_data_path: str = "training_data/pretrain.bin"
    sft_data_path: str = "training_data/sft.jsonl"

    device: str = "auto"
    dtype: str = "float32"
    eval_interval: int = 200
    log_interval: int = 20
    eval_iters: int = 30

    max_new_tokens: int = 512
    temperature: float = 0.8
    top_k: int = 100
    top_p: float = 0.9

    def estimate_params(self):
        head_dim = self.n_embd // self.n_head
        kv_embd = self.n_kv_head * head_dim
        # attn: q + k + v + out
        attn_q = self.n_embd * self.n_embd
        attn_k = self.n_embd * kv_embd
        attn_v = self.n_embd * kv_embd
        attn_out = self.n_embd * self.n_embd
        attn_params = attn_q + attn_k + attn_v + attn_out
        mlp_params = 12 * self.n_embd * self.n_embd  # SwiGLU
        norm_params = 2 * self.n_embd
        block_params = attn_params + mlp_params + norm_params
        blocks_total = block_params * self.n_layer

        wte = self.vocab_size * self.n_embd
        wpe = 0 if self.use_rope else self.block_size * self.n_embd
        ln_f = self.n_embd
        total_tied = wte + wpe + blocks_total + ln_f
        lm_head = self.vocab_size * self.n_embd
        total_untied = total_tied + lm_head

        return {
            "wte": wte,
            "wpe": wpe,
            "per_block": block_params,
            "blocks_total": blocks_total,
            "ln_f": ln_f,
            "lm_head_if_untied": lm_head,
            "total_tied": total_tied,
            "total_untied": total_untied,
            "total_tied_M": total_tied / 1e6,
            "total_untied_M": total_untied / 1e6,
            "n_kv_head": self.n_kv_head,
            "head_dim": head_dim,
        }

    def to_dict(self):
        d = asdict(self)
        d["params"] = self.estimate_params()
        return d

@dataclass
class LunaConfigTiny(LunaConfig):
    name: str = "Luna Light 1 Tiny (Railway <10 min, ~5M params)"
    vocab_size: int = 4096
    block_size: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 256
    max_iters: int = 1000
    ft_max_iters: int = 400

@dataclass
class LunaConfigSmall(LunaConfig):
    name: str = "Luna Light 1 Small (15M params, 30-60 min)"
    vocab_size: int = 8000
    block_size: int = 1024
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2
    n_embd: int = 384
    max_iters: int = 3000
    ft_max_iters: int = 800

@dataclass
class LunaConfigChat(LunaConfig):
    name: str = "Luna Light 1 Chat (Best conversational, ~20M)"
    vocab_size: int = 8000
    block_size: int = 1024
    n_layer: int = 8
    n_head: int = 8
    n_kv_head: int = 2
    n_embd: int = 384
    max_iters: int = 3500
    ft_max_iters: int = 1000

@dataclass
class LunaConfigMedium(LunaConfig):
    name: str = "Luna Light 1 Medium (50M params, 1GB RAM)"
    vocab_size: int = 16000
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4
    n_embd: int = 512
    max_iters: int = 6000
    ft_max_iters: int = 1200

def get_config(variant="small"):
    mapping = {
        "tiny": LunaConfigTiny(),
        "small": LunaConfigSmall(),
        "chat": LunaConfigChat(),
        "medium": LunaConfigMedium(),
    }
    return mapping.get(variant, LunaConfigSmall())

if __name__ == "__main__":
    for v in ["tiny","small","chat","medium"]:
        cfg = get_config(v)
        p = cfg.estimate_params()
        print(f"{v:6} | {cfg.name:50} | L={cfg.n_layer} H={cfg.n_head}/{cfg.n_kv_head} Embd={cfg.n_embd} Vocab={cfg.vocab_size} Block={cfg.block_size} | tied {p['total_tied']:,} ({p['total_tied_M']:.2f}M) untied {p['total_untied_M']:.2f}M")
