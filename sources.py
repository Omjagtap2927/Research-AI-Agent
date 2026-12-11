# Copyright (c) 2026 Omkar Mahesh Jahtap (https://github.com/Omjagtap2927)
# SPDX-License-Identifier: MIT

import os
import re
import time
import requests
import xml.etree.ElementTree as ET
from tavily import TavilyClient

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# Peer-reviewed / academic repositories targeted by Tavily include_domains.
ACADEMIC_DOMAINS = [
    "arxiv.org",
    "semanticscholar.org",
    "wiley.com",
    "springer.com",
    "sciencedirect.com",
    "jstor.org",
    "nber.org",
    "ncbi.nlm.nih.gov",
    "eric.ed.gov",
]


def _term_tokens(term: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", term.lower())


def _contains_all_required_terms(text: str, required_terms: list[str]) -> bool:
    tokens = set(_term_tokens(text))
    return all(
        term_tokens and all(token in tokens for token in term_tokens)
        for term_tokens in (_term_tokens(term) for term in required_terms)
    )


def search_academic(
    query: str,
    required_terms: list[str] | None = None,
    focus_terms: list[str] | None = None,
) -> list[dict]:
    results = []
    query_words = [w.lower() for w in query.split() if len(w) > 3]
    required_terms = required_terms or []
    focus_terms = focus_terms or []
    required_words = list(dict.fromkeys(
        word for term in required_terms for word in _term_tokens(term)
    ))
    focus_words = list(dict.fromkeys(
        word for term in focus_terms for word in _term_tokens(term)
    ))

    # arXiv — require every entity and mechanism token for paper-focused searches.
    try:
        url = "http://export.arxiv.org/api/query"
        search_words = required_words or query_words[:5]
        key_terms = " AND ".join(f"all:{word}" for word in search_words)
        if focus_words:
            focus_clause = " OR ".join(f"all:{word}" for word in focus_words)
            key_terms = f"{key_terms} AND ({focus_clause})"
        resp = requests.get(url, params={"search_query": key_terms, "max_results": 5, "sortBy": "relevance"}, timeout=10)
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            title = (entry.find("atom:title", ns).text or "").strip()
            summary = (entry.find("atom:summary", ns).text or "").strip()
            combined = (title + " " + summary).lower()
            relevant = (
                _contains_all_required_terms(combined, required_terms)
                if required_terms
                else sum(1 for w in query_words if w in combined) >= min(2, len(query_words))
            )
            if relevant:
                results.append({
                    "title": title,
                    "url": entry.find("atom:id", ns).text.strip(),
                    "content": summary[:4000],
                    "source_type": "academic",
                    "domain": "arxiv"
                })
    except Exception:
        pass

    # Semantic Scholar — best for CS/AI topics
    try:
        scholar_query = " ".join(required_terms + focus_terms) if required_terms else query
        resp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": scholar_query, "limit": 5, "fields": "title,abstract,url,year"},
            timeout=10
        )
        for p in resp.json().get("data", []):
            if not p.get("abstract"):
                continue
            combined = (p["title"] + " " + p["abstract"]).lower()
            relevant = (
                _contains_all_required_terms(combined, required_terms)
                if required_terms
                else sum(1 for w in query_words if w in combined) >= min(2, len(query_words))
            )
            if relevant:
                results.append({
                    "title": p["title"],
                    "url": p.get("url", f"https://www.semanticscholar.org/paper/{p['paperId']}"),
                    "content": p["abstract"][:4000],
                    "source_type": "academic",
                    "domain": "semantic_scholar"
                })
    except Exception:
        pass

    # Tavily — peer-reviewed repository results via include_domains.
    try:
        tavily_results = search_academic_tavily(query, required_terms, focus_terms)
        results.extend(tavily_results)
    except Exception:
        pass

    return results


def search_academic_tavily(
    query: str,
    required_terms: list[str] | None = None,
    focus_terms: list[str] | None = None,
) -> list[dict]:
    """Tavily academic search restricted to peer-reviewed repositories.

    Uses ``include_domains`` to limit results to academic sources and appends
    an empirical-study qualifier so general policy/news articles do not
    dominate the context.
    """
    results = []
    required_terms = required_terms or []
    focus_terms = focus_terms or []

    required_words = list(
        dict.fromkeys(
            word for term in required_terms for word in _term_tokens(term)
        )
    )
    focus_words = list(
        dict.fromkeys(
            word for term in focus_terms for word in _term_tokens(term)
        )
    )

    # Combine all required entities + an empirical-study qualifier.
    query_parts: list[str] = []
    if required_words:
        query_parts.append(" AND ".join(f'"{w}"' for w in required_words))
    if focus_words:
        query_parts.append("(" + " OR ".join(f'"{w}"' for w in focus_words) + ")")
    query_parts.append('("empirical study" OR "quantitative analysis")')
    full_query = " AND ".join(query_parts)

    try:
        resp = tavily.search(
            query=full_query,
            max_results=8,
            search_depth="basic",
            include_domains=ACADEMIC_DOMAINS,
        )
        for r in resp.get("results", []):
            url = r.get("url", "")
            domain = ""
            if url:
                domain = url.split("//")[-1].split("/")[0]
            results.append(
                {
                    "title": r.get("title", ""),
                    "url": url,
                    "content": r.get("content", "")[:800],
                    "source_type": "academic",
                    "domain": domain,
                }
            )
    except Exception:
        pass
    return results


def search_news(query: str) -> list[dict]:
    results = []
    try:
        resp = tavily.search(query=query, max_results=4, search_depth="advanced", topic="news")
        for r in resp.get("results", []):
            results.append({
                "title": r["title"],
                "url": r["url"],
                "content": r["content"][:800],
                "source_type": "news",
                "domain": "tavily_news"
            })
    except Exception:
        pass
    return results


def search_sentiment(query: str) -> list[dict]:
    results = []

    # Reddit via Tavily (site-scoped)
    try:
        resp = tavily.search(query=f"site:reddit.com {query}", max_results=3, search_depth="basic")
        for r in resp.get("results", []):
            results.append({
                "title": r["title"],
                "url": r["url"],
                "content": r["content"][:600],
                "source_type": "sentiment",
                "domain": "reddit"
            })
    except Exception:
        pass

    # Hacker News via Algolia
    try:
        resp = requests.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "tags": "story", "hitsPerPage": 3},
            timeout=10
        )
        for hit in resp.json().get("hits", []):
            if hit.get("url"):
                results.append({
                    "title": hit["title"],
                    "url": hit["url"],
                    "content": f"HN points: {hit.get('points', 0)} | Comments: {hit.get('num_comments', 0)}",
                    "source_type": "sentiment",
                    "domain": "hackernews"
                })
    except Exception:
        pass

    return results


def search_general(query: str) -> list[dict]:
    results = []
    try:
        resp = tavily.search(query=query, max_results=4, search_depth="advanced")
        for r in resp.get("results", []):
            results.append({
                "title": r["title"],
                "url": r["url"],
                "content": r["content"][:800],
                "source_type": "general",
                "domain": "tavily"
            })
    except Exception:
        pass
    return results


ROUTER = {
    "academic": search_academic,
    "news": search_news,
    "sentiment": search_sentiment,
    "general": search_general,
}


def route_and_search(queries: list[dict]) -> list[dict]:
    """Route each query to the appropriate source API."""
    all_results = []
    for q in queries:
        source_type = q.get("source_type", "general")
        fn = ROUTER.get(source_type, search_general)
        if source_type == "academic":
            results = search_academic(
                q["query"],
                q.get("required_terms"),
                q.get("focus_terms"),
            )
        else:
            results = fn(q["query"])
        for r in results:
            r["angle"] = q.get("angle", "")
            r["query_used"] = q["query"]
        all_results.extend(results)
        time.sleep(0.3)  # rate limit courtesy
    return all_results
