"""
Luna Cleaner — Quality Filtering + Deduplication
This is exactly how LLM companies turn raw crawled text into training data.

Pipeline per research papers:
- Gopher rules (DeepMind): symbol/word ratio, mean word length, stopword presence, bullet points
- C4 rules: reject if >30% lines repeat, etc
- Language detection (fastText ideally, but we do simple ASCII + heuristic for Railway)
- Exact dedup: SHA256 hash
- Fuzzy dedup: MinHash (we implement simple char n-gram jaccard for Railway trial; full MinHash LSH for prod)

Based on: DeepMind Gopher (2021), C4 (Raffel 2020), FineWeb paper (2024)
"""

import hashlib
import re
from collections import Counter

class QualityFilter:
    def __init__(self):
        self.stopwords = set(["the","and","of","to","a","in","is","it","you","that","he","was","for","on","are","with","as","I","his","they","be","at","one","have","this"])

    def gopher_filter(self, text: str) -> tuple[bool, str]:
        """Return (pass, reason) — Gopher heuristic rules"""
        words = text.split()
        if len(words) < 50:
            return False, "too_short"
        if len(words) > 10000:
            return False, "too_long"

        # mean word length 3-10
        mean_len = sum(len(w) for w in words) / len(words)
        if mean_len < 3 or mean_len > 10:
            return False, f"mean_word_len_{mean_len:.1f}"

        # symbol to word ratio
        # count hash, etc? For Gopher: if >0.1 symbol/word? We'll approximate
        symbol_count = sum(1 for c in text if c in "#{}[]()|\\")
        if symbol_count / len(words) > 0.5:
            return False, "too_many_symbols"

        # stopword check: at least 2 stopwords
        stop_count = sum(1 for w in words if w.lower() in self.stopwords)
        if stop_count < 2:
            return False, "no_stopwords"

        # bullet points: if 90% lines start with bullet -> bad
        lines = text.split("\n")
        bullet_lines = sum(1 for l in lines if l.strip().startswith(("-", "*", "•")))
        if len(lines) > 3 and bullet_lines / len(lines) > 0.9:
            return False, "too_many_bullets"

        # repetition: >30% duplicate lines?
        line_counter = Counter(lines)
        if line_counter:
            most_common = line_counter.most_common(1)[0][1]
            if most_common / len(lines) > 0.3 and len(lines) > 5:
                return False, "repetitive_lines"

        return True, "pass"

    def c4_filter(self, text: str) -> tuple[bool,str]:
        """C4 bad word / etc"""
        # simple toxic? We'll use small blocklist
        bad_patterns = ["lorem ipsum"]  # placeholder, real C4 has huge list
        lower = text.lower()
        for pat in bad_patterns:
            if pat in lower and len(text) < 200:
                return False, f"c4_bad_{pat}"

        # No curly brace heavy?
        if text.count("{") > 10:
            return False, "curly_brace_heavy"

        return True, "pass"

    def is_english(self, text: str) -> bool:
        # Very simple: if >60% ascii letters and contains common english words
        # Real pipeline uses fastText lang classifier (like FineWeb threshold 0.65)
        # For Railway we keep light
        if not text:
            return False
        ascii_letters = sum(1 for c in text if 'a' <= c.lower() <= 'z')
        ratio = ascii_letters / max(1, len(text))
        if ratio < 0.4:
            return False
        # check english vocab presence
        words = text.lower().split()[:100]
        eng_hits = sum(1 for w in words if w in self.stopwords)
        return eng_hits >= 2 or ratio > 0.6

    def passes(self, text: str) -> tuple[bool, dict]:
        g_ok, g_reason = self.gopher_filter(text)
        if not g_ok:
            return False, {"stage": "gopher", "reason": g_reason}
        c_ok, c_reason = self.c4_filter(text)
        if not c_ok:
            return False, {"stage": "c4", "reason": c_reason}
        if not self.is_english(text):
            return False, {"stage": "lang", "reason": "not_english"}
        return True, {"stage": "all", "reason": "pass"}

class LunaCleaner:
    def __init__(self):
        self.quality = QualityFilter()
        self.seen_hashes = set()

    def hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode('utf-8', errors='ignore')).hexdigest()

    def deduplicate_exact(self, text: str) -> bool:
        """Returns True if duplicate (should drop)"""
        h = self.hash_text(text)
        if h in self.seen_hashes:
            return True
        self.seen_hashes.add(h)
        return False

    # Simple MinHash-like fuzzy dedup: Jaccard of 5-grams
    def jaccard_sim(self, a: str, b: str, n=5) -> float:
        def ngrams(s, n):
            return set(s[i:i+n] for i in range(len(s)-n+1))
        fa = ngrams(a, n)
        fb = ngrams(b, n)
        if not fa or not fb:
            return 0.0
        return len(fa & fb) / len(fa | fb)

    def clean(self, doc: dict) -> dict:
        text = doc.get("text", "")
        # Quality
        ok, meta = self.quality.passes(text)
        if not ok:
            return {"keep": False, "doc": doc, "filter": meta}

        # Exact dedup
        if self.deduplicate_exact(text):
            return {"keep": False, "doc": doc, "filter": {"stage":"dedup_exact","reason":"sha256_duplicate"}}

        # Could add fuzzy here for production — skip for trial to keep fast

        return {"keep": True, "doc": doc, "filter": {"stage":"pass"}}

if __name__ == "__main__":
    cleaner = LunaCleaner()
    tests = [
        "Hi",
        "Lorem ipsum " * 20,
        "This is a good document. Luna Light 1 is a helpful chatbot. Small light big help. "*20,
        " ".join(["- bullet"]*100)
    ]
    for t in tests:
        res = cleaner.clean({"text": t, "url":"test"})
        print(res["keep"], res["filter"])
