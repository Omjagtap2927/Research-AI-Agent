import os
import time
import requests
import xml.etree.ElementTree as ET
from tavily import TavilyClient

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def search_academic(query: str) -> list[dict]:
    results = []
    query_words = [w.lower() for w in query.split() if len(w) > 3]

    # arXiv — search key terms in title OR abstract
    try:
        url = "http://export.arxiv.org/api/query"
        # Build query from individual key words joined with AND for precision
        key_terms = " AND ".join(f'all:{w}' for w in query_words[:5])
        resp = requests.get(url, params={"search_query": key_terms, "max_results": 5, "sortBy": "relevance"}, timeout=10)
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            title = entry.find("atom:title", ns).text.strip()
            summary = (entry.find("atom:summary", ns).text or "").strip()
            combined = (title + " " + summary).lower()
            # Require at least 2 query words to match
            if sum(1 for w in query_words if w in combined) >= min(2, len(query_words)):
                results.append({
                    "title": title,
                    "url": entry.find("atom:id", ns).text.strip(),
                    "content": summary[:800],
                    "source_type": "academic",
                    "domain": "arxiv"
                })
    except Exception:
        pass

    # Semantic Scholar — best for CS/AI topics
    try:
        resp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": query, "limit": 5, "fields": "title,abstract,url,year"},
            timeout=10
        )
        for p in resp.json().get("data", []):
            if not p.get("abstract"):
                continue
            combined = (p["title"] + " " + p["abstract"]).lower()
            if sum(1 for w in query_words if w in combined) >= min(2, len(query_words)):
                results.append({
                    "title": p["title"],
                    "url": p.get("url", f"https://www.semanticscholar.org/paper/{p['paperId']}"),
                    "content": p["abstract"][:800],
                    "source_type": "academic",
                    "domain": "semantic_scholar"
                })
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
        results = fn(q["query"])
        for r in results:
            r["angle"] = q.get("angle", "")
            r["query_used"] = q["query"]
        all_results.extend(results)
        time.sleep(0.3)  # rate limit courtesy
    return all_results
