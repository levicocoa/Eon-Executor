"""
Luna Crawler — Crawl4AI Adapter
Implements the github.com/unclecode/crawl4AI library for LLM-ready crawling.

Crawl4AI is open-source LLM-friendly crawler:
- pip install -U crawl4ai && crawl4ai-setup (needs playwright browsers)
- AsyncWebCrawler returns result.markdown (clean, LLM-ready)
- Features: async browser pool, caching, content filtering, CSS/XPath/LLM extraction, deep crawl BFS/DFS, media/links

We use it alongside trafilatura: Crawl4AI handles JS-heavy pages, trafilatura handles static.
"""

import os
import asyncio
import json
from typing import List, Dict
import hashlib

# Try import crawl4ai
try:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
    from crawl4ai.content_filter_strategy import PruningContentFilter
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
    HAS_CRAWL4AI = True
except ImportError:
    HAS_CRAWL4AI = False
    print("[Crawl4AI] Not installed — install with pip install -U crawl4ai && crawl4ai-setup")

class Crawl4AIAdapter:
    def __init__(self, headless=True, cache_mode=None, verbose=False):
        if not HAS_CRAWL4AI:
            raise RuntimeError("crawl4ai not installed. pip install -U crawl4ai")

        self.browser_config = BrowserConfig(headless=headless, verbose=verbose)

        # Default run config with pruning filter for cleaner markdown (removes boilerplate)
        # PruningContentFilter threshold 0.5 keeps relevant content
        self.default_run_config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS if cache_mode is None else cache_mode,
            markdown_generator=DefaultMarkdownGenerator(
                content_filter=PruningContentFilter(threshold=0.48, threshold_type="fixed")
            ) if verbose else None,
        )

    async def crawl_single(self, url: str, run_config=None) -> Dict:
        cfg = run_config or self.default_run_config
        async with AsyncWebCrawler(config=self.browser_config) as crawler:
            result = await crawler.arun(url=url, config=cfg)
            if result.success:
                return {
                    "url": url,
                    "title": result.metadata.get("title","") if result.metadata else "",
                    "markdown": result.markdown or "",
                    "html": result.html or "",
                    "text": result.markdown or result.cleaned_html or "",
                    "links": result.links or [],
                    "success": True,
                }
            else:
                return {"url": url, "success": False, "error": result.error_message}

    async def crawl_many(self, urls: List[str], max_concurrent=5) -> List[Dict]:
        # Use dispatcher for memory adaptive parallel
        try:
            from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher
            dispatcher = MemoryAdaptiveDispatcher(
                memory_threshold_percent=80.0,
                max_session_permit=max_concurrent,
            )
            async with AsyncWebCrawler(config=self.browser_config) as crawler:
                results = await crawler.arun_many(urls=urls, config=self.default_run_config, dispatcher=dispatcher)
                docs = []
                for r in results:
                    if r.success:
                        docs.append({
                            "url": r.url,
                            "title": r.metadata.get("title","") if r.metadata else "",
                            "markdown": r.markdown or "",
                            "text": r.markdown or "",
                            "success": True,
                            "hash": hashlib.sha256((r.markdown or "").encode('utf-8')).hexdigest()[:16]
                        })
                    else:
                        docs.append({"url": r.url, "success": False, "error": r.error_message})
                return docs
        except ImportError:
            # Fallback sequential
            docs = []
            for url in urls:
                doc = await self.crawl_single(url)
                docs.append(doc)
            return docs

    def crawl(self, urls: List[str], output_path="training_data/crawl4ai.jsonl", max_concurrent=5):
        """Sync wrapper for async crawl_many"""
        async def _run():
            return await self.crawl_many(urls, max_concurrent=max_concurrent)

        docs = asyncio.run(_run())

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        kept = 0
        with open(output_path, "w", encoding="utf-8") as f:
            for doc in docs:
                if doc.get("success") and doc.get("text"):
                    # Quality filter minimal
                    if len(doc["text"]) < 100:
                        continue
                    f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    kept += 1

        print(f"[Crawl4AI] Crawled {len(docs)} URLs, kept {kept} docs to {output_path}")

        # Also create combined txt corpus for tokenizer
        corpus_path = "training_data/luna_corpus_crawl4ai.txt"
        with open(corpus_path, "w", encoding="utf-8") as f:
            for doc in docs:
                if doc.get("text"):
                    f.write(doc["text"] + "\n\n")

        print(f"[Crawl4AI] Combined corpus saved to {corpus_path}")

        return docs

# Helper for quick use
def crawl_with_crawl4ai(urls, limit=20, output="training_data/crawl4ai.jsonl"):
    if not HAS_CRAWL4AI:
        print("[Crawl4AI] Not available, please install")
        return []

    adapter = Crawl4AIAdapter()
    # Limit urls
    urls = urls[:limit]
    return adapter.crawl(urls, output_path=output)

# Default seeds for Luna — general knowledge to make her smarter conversational
DEFAULT_CRAWL4AI_SEEDS = [
    "https://en.wikipedia.org/wiki/Large_language_model",
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
    "https://en.wikipedia.org/wiki/Natural_language_processing",
    "https://en.wikipedia.org/wiki/Python_(programming_language)",
    "https://fastapi.tiangolo.com/",
    "https://en.wikipedia.org/wiki/Conversation",
    "https://en.wikipedia.org/wiki/Helpfulness",
]

if __name__ == "__main__":
    if HAS_CRAWL4AI:
        docs = crawl_with_crawl4ai(DEFAULT_CRAWL4AI_SEEDS[:3], limit=3)
        print(f"Got {len(docs)} docs")
    else:
        print("Install crawl4ai first")
