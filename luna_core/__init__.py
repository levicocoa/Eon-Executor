"""
Luna Light 1 — from scratch core (lazy imports to avoid torch requirement at import time)
"""
# Do not import torch-heavy modules at top level to allow config testing without torch
try:
    from .config import get_config, LunaConfig
except Exception:
    get_config = None
    LunaConfig = None

# Model and tokenizer imported lazily via functions
def get_model(*args, **kwargs):
    from .model import LunaGPT
    return LunaGPT(*args, **kwargs)

def get_tokenizers():
    from .tokenizer import CharTokenizer, BPETokenizer
    return CharTokenizer, BPETokenizer

__all__ = ["get_config", "LunaConfig"]
