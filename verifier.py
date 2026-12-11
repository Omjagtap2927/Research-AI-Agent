# Copyright (c) 2026 Omkar Mahesh Jahtap (https://github.com/Omjagtap2927)
# SPDX-License-Identifier: MIT

import json
import os
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from groq import RateLimitError
from prompts import (
    CLAIM_EXTRACTION_PROMPT,
    CREDIBILITY_SCORE_PROMPT,
    CROSS_VERIFY_PROMPT,
    HALLUCINATION_CHECK_PROMPT,
)

load_dotenv()

DOMAIN_BASE_SCORES = {
    "arxiv": 9,
    "semantic_scholar": 9,
    "tavily_news": 6,
    "reddit": 3,
    "hackernews": 4,
    "tavily": 5,
}


def _llm():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise ValueError("GROQ_API_KEY is not set. Add it in Streamlit Cloud secrets.")
    return ChatGroq(model="qwen/qwen3.8-27b", temperature=0.1, api_key=key)


def _invoke(prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return _llm().invoke([HumanMessage(content=prompt)]).content
        except RateLimitError:
            if attempt < retries - 1:
                time.sleep(20 * (attempt + 1))
            else:
                raise


def _parse_json(text: str):
    try:
        start = text.find("[") if "[" in text else text.find("{")
        end = text.rfind("]") + 1 if "[" in text else text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return None


def score_credibility(doc: dict) -> float:
    base = DOMAIN_BASE_SCORES.get(doc.get("domain", ""), 5)
    prompt = CREDIBILITY_SCORE_PROMPT.format(
        url=doc["url"],
        title=doc.get("title", ""),
        snippet=doc.get("content", "")[:300],
    )
    try:
        resp = _invoke(prompt)
        parsed = _parse_json(resp)
        if parsed and "score" in parsed:
            return round((base + float(parsed["score"])) / 2, 1)
    except Exception:
        pass
    return float(base)


def extract_claims(doc: dict, source_id: int) -> list[dict]:
    prompt = CLAIM_EXTRACTION_PROMPT.format(
        source_id=source_id,
        url=doc["url"],
        text=doc.get("content", "")[:1000],
    )
    try:
        resp = _invoke(prompt)
        parsed = _parse_json(resp)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    return []


def cross_verify(topic: str, all_claims: list[dict]) -> str:
    claims_text = "\n".join(
        f"[{c['source_id']}] ({c['type']}) {c['claim']}"
        for c in all_claims
    )
    prompt = CROSS_VERIFY_PROMPT.format(topic=topic, claims=claims_text)
    return _invoke(prompt)


def hallucination_check(output: str, citation_registry_text: str) -> dict:
    prompt = HALLUCINATION_CHECK_PROMPT.format(
        output=output,
        citation_registry=citation_registry_text,
    )
    try:
        resp = _invoke(prompt)
        parsed = _parse_json(resp)
        if parsed:
            return parsed
    except Exception:
        pass
    return {"passed": [], "failed": []}


def run_verification(topic: str, docs: list[dict], registry) -> tuple[str, list[dict]]:
    topic_words = [w.lower() for w in topic.split() if len(w) > 3]
    all_claims = []
    for doc in docs[:12]:
        doc_text = (doc.get("title", "") + " " + doc.get("content", "")).lower()
        match_count = sum(1 for w in topic_words if w in doc_text)
        # Accept doc if at least 1 topic word matches
        if match_count < 1:
            continue
        cid = registry._url_to_id.get(doc["url"])
        if not cid:
            continue
        score = score_credibility(doc)
        doc["credibility_score"] = score
        if score >= 4:
            claims = extract_claims(doc, cid)
            all_claims.extend(claims)

    report = cross_verify(topic, all_claims[:40])
    return report, all_claims
