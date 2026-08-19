"""
Luna Web Crawler — Extractor
Uses Trafilatura (SOTA for LLM training data per FineWeb paper) + BeautifulSoup fallback.

This is HOW real AI labs build datasets:
- Fetch HTML
- Extract main text (boilerplate removal)
- Metadata extraction

Trafilatura is used by FineWeb (15T tokens dataset, HuggingFace) and is the best open-source extractor.
"""

import trafilatura
from bs4 import BeautifulSoup

class TrafilaturaExtractor:
    def __init__(self):
        print("[Extractor] TrafilaturaExtractor ready — SOTA for Common Crawl WARC -> text")

    def extract(self, html: str, url: str = None) -> dict:
        # Try trafilatura first
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            with_metadata=True,
            favor_precision=False,
            favor_recall=True,
        )

        metadata = trafilatura.extract_metadata(html)
        title = ""
        if metadata:
            title = metadata.title or ""

        # Fallback to BS4 if trafilatura fails
        if not text or len(text) < 100:
            soup = BeautifulSoup(html, 'lxml')
            # Remove script/style
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            if not title:
                title_tag = soup.find('title')
                title = title_tag.get_text() if title_tag else ""

        return {
            "url": url,
            "title": title,
            "text": text or "",
            "html_len": len(html),
            "text_len": len(text) if text else 0,
            "extractor": "trafilatura" if text else "bs4_fallback"
        }

if __name__ == "__main__":
    extractor = TrafilaturaExtractor()
    html_sample = "<html><head><title>Test</title></head><body><h1>Luna Light 1</h1><p>Small light big help 🌙</p></body></html>"
    print(extractor.extract(html_sample, "https://example.com"))
