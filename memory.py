# Copyright (c) 2026 Omkar Mahesh Jahtap (https://github.com/Omjagtap2927)
# SPDX-License-Identifier: MIT

import hashlib
import re


class CitationRegistry:
    def __init__(self):
        self._registry = {}  # id -> {title, url, content, domain, source_type}
        self._url_to_id = {}
        self._counter = 1

    def register(self, doc: dict) -> int:
        url = doc["url"]
        if url in self._url_to_id:
            return self._url_to_id[url]
        cid = self._counter
        self._registry[cid] = {
            "title": doc.get("title", ""),
            "url": url,
            "content": doc.get("content", ""),
            "domain": doc.get("domain", ""),
            "source_type": doc.get("source_type", "general"),
        }
        self._url_to_id[url] = cid
        self._counter += 1
        return cid

    def get(self, cid: int) -> dict:
        return self._registry.get(cid, {})

    def format_for_prompt(self) -> str:
        lines = []
        for cid, doc in self._registry.items():
            lines.append(f"[{cid}] {doc['title']} — {doc['url']}\nSource detail: {doc['content'][:1200]}")
        return "\n\n".join(lines)

    def format_sources_list(self) -> str:
        return "\n".join(
            f"[{cid}] {doc['title']} — {doc['url']}"
            for cid, doc in self._registry.items()
        )

    def all_docs(self) -> dict:
        return self._registry


def _content_hash(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode()).hexdigest()


def deduplicate(docs: list[dict]) -> list[dict]:
    """Remove duplicate and near-duplicate documents by URL and content hash."""
    seen_urls = set()
    seen_hashes = set()
    unique = []
    for doc in docs:
        url = doc.get("url", "")
        h = _content_hash(doc.get("content", ""))
        if url in seen_urls or h in seen_hashes:
            continue
        seen_urls.add(url)
        seen_hashes.add(h)
        unique.append(doc)
    return unique


def clean_content(text: str) -> str:
    """Strip boilerplate patterns, excess whitespace, and HTML artifacts."""
    text = re.sub(r"<[^>]+>", " ", text)                        # HTML tags
    text = re.sub(r"(cookie|subscribe|newsletter|sign up|advertisement).{0,80}", "", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+", "", text)                          # bare URLs in body
    text = re.sub(r"\s{2,}", " ", text)                          # excess whitespace
    return text.strip()


def build_results_summary(docs: list[dict], registry: CitationRegistry) -> str:
    """Assign citation IDs and return a formatted summary for LLM prompts."""
    lines = []
    for doc in docs:
        cid = registry.register(doc)
        cleaned = clean_content(doc.get("content", ""))[:1200]
        lines.append(
            f"[{cid}] ({doc.get('source_type','?')}) "
            f"{doc.get('title','')}\n{cleaned}"
        )
    return "\n\n".join(lines)
