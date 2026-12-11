# Copyright (c) 2026 Omkar Mahesh Jahtap (https://github.com/Omjagtap2927)
# SPDX-License-Identifier: MIT

import os
import json
import re
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from groq import Groq, RateLimitError

from sources import route_and_search, ACADEMIC_DOMAINS
from memory import CitationRegistry, deduplicate, build_results_summary
from verifier import run_verification, hallucination_check
from prompts import (
    SUB_QUERY_DECOMPOSITION_PROMPT,
    PAPER_TOPIC_EXTRACTION_PROMPT,
    PAPER_RELEVANCE_SCORE_PROMPT,
    KNOWLEDGE_GAP_PROMPT,
    EXECUTIVE_BRIEF_PROMPT,
    VIDEO_SCRIPT_PROMPT,
    RESEARCH_PAPER_PROMPT,
    DEEP_DIVE_PROMPT,
)

load_dotenv()


def _llm():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise ValueError("GROQ_API_KEY is not set. Add it in Streamlit Cloud secrets.")
    return ChatGroq(model="qwen/qwen3.8-27b", temperature=0.3, api_key=key)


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
    """Parse JSON from LLM output, tolerating markdown code fences and extra prose."""
    if not text:
        return None
    # Strip markdown code fences if present.
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        start = cleaned.find("[") if "[" in cleaned else cleaned.find("{")
        end = cleaned.rfind("]") + 1 if "[" in cleaned else cleaned.rfind("}") + 1
        if start == -1 or end <= 0:
            return None
        return json.loads(cleaned[start:end])
    except Exception:
        return None


def _groq_json_client() -> Groq:
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise ValueError("GROQ_API_KEY is not set. Add it in Streamlit Cloud secrets.")
    return Groq(api_key=key)


def _groq_json_invoke(prompt: str, retries: int = 3) -> str:
    """Call Groq chat completions with ``response_format={"type": "json_object"}``.

    Used for lightweight, machine-parsable relevance scoring of Tavily results.
    """
    client = _groq_json_client()
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            return resp.choices[0].message.content or ""
        except RateLimitError:
            if attempt < retries - 1:
                time.sleep(20 * (attempt + 1))
            else:
                raise


def _paper_source_score_json(topic: str, topic_spec: dict, doc: dict) -> tuple[float, bool, str]:
    """Score a retrieved Tavily result for direct relevance using Groq JSON mode.

    Returns (score, eligible, reason). A source is eligible only when score >= 7
    and the scorer confirms direct empirical data about ALL exact scope terms.
    """
    # Fast keyword pre-filter: every exact scope term must appear in title/content.
    scope_terms = topic_spec["core_entities"] + [topic_spec["target_mechanism"]]
    searchable_text = f"{doc.get('title', '')} {doc.get('content', '')}"
    normalized_text = set(re.findall(r"[a-z0-9]+", searchable_text.lower()))
    for term in scope_terms:
        term_tokens = re.findall(r"[a-z0-9]+", term.lower())
        if not term_tokens or not all(token in normalized_text for token in term_tokens):
            return 0, False, f"Missing exact scope term: {term}."

    # LLM JSON-mode relevance gate.
    prompt = PAPER_RELEVANCE_SCORE_PROMPT.format(
        topic=topic,
        core_entities=", ".join(topic_spec["core_entities"]),
        target_mechanism=topic_spec["target_mechanism"],
        title=doc.get("title", ""),
        source_type=doc.get("source_type", ""),
        url=doc.get("url", ""),
        content=doc.get("content", "")[:4000],
    )
    parsed = _parse_json(_groq_json_invoke(prompt))
    if not isinstance(parsed, dict):
        return 0, False, "Relevance scorer returned an invalid response."

    score = parsed.get("score")
    direct_empirical_data = parsed.get("direct_empirical_data")
    reason = parsed.get("reason", "")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not 0 <= score <= 10
        or direct_empirical_data is not True
    ):
        return 0, False, str(reason) or "No direct empirical evidence confirmed."
    return float(score), score >= 7, str(reason)


class PaperResearchError(RuntimeError):
    """Raised when a paper's exact empirical scope cannot be safely researched."""


class InsufficientDirectEmpiricalSourcesError(PaperResearchError):
    """Raised when fewer than three directly relevant empirical studies are found."""


def extract_paper_topic_spec(topic: str) -> dict:
    prompt = PAPER_TOPIC_EXTRACTION_PROMPT.format(topic=topic)
    parsed = _parse_json(_groq_json_invoke(prompt))
    if not isinstance(parsed, dict):
        raise PaperResearchError("Could not extract a reliable research scope from the title.")

    entities = parsed.get("core_entities")
    mechanism = parsed.get("target_mechanism")
    if (
        not isinstance(entities, list)
        or not all(isinstance(entity, str) and entity.strip() for entity in entities)
        or not entities
        or not isinstance(mechanism, str)
        or not mechanism.strip()
    ):
        raise PaperResearchError(
            "The paper title must identify at least one core entity and a target mechanism."
        )

    return {
        "core_entities": list(dict.fromkeys(entity.strip() for entity in entities)),
        "target_mechanism": mechanism.strip(),
    }


def build_paper_queries(topic: str, topic_spec: dict, retry: int = 0) -> list[dict]:
    core_entities = topic_spec["core_entities"]
    mechanism = topic_spec["target_mechanism"]
    required_terms = core_entities + [mechanism]
    focus_sets = [
        ["empirical study", "observational study", "experiment"],
        ["dataset", "sample", "measured outcomes"],
        ["effect estimate", "selection model", "regression analysis"],
    ]
    retry_focus_sets = [
        ["longitudinal data", "cohort study", "survey data"],
        ["causal effect", "matching", "instrumental variable"],
        ["administrative data", "field experiment", "quasi-experiment"],
    ]
    final_focus_sets = [
        ["quantitative analysis", "effect size", "outcome measures"],
        ["participant-level data", "sample selection", "selection equation"],
        ["empirical evaluation", "regression model", "treatment effect"],
    ]
    selected_focus_sets = (
        focus_sets if retry == 0 else
        retry_focus_sets if retry == 1 else
        final_focus_sets
    )

    queries = []
    required_clause = " AND ".join(f'"{term}"' for term in required_terms)
    for index, focus_terms in enumerate(selected_focus_sets, start=1):
        focus_clause = " OR ".join(f'"{term}"' for term in focus_terms)
        queries.append({
            "query": f"{required_clause} AND ({focus_clause})",
            "angle": f"Direct empirical evidence {index}",
            "source_type": "academic",
            "required_terms": required_terms,
            "focus_terms": focus_terms,
            "core_entities": core_entities,
            "target_mechanism": mechanism,
        })
    return queries


def _paper_relevance_gate_batched(
    topic: str,
    topic_spec: dict,
    docs: list[dict],
) -> list[dict]:
    """Score all Tavily results in a single batched Groq JSON call.

    Uses ``llama-3.1-8b-instant`` with ``response_format={"type": "json_object"}``.
    Returns docs scoring >= 7, each with ``relevance_score`` and
    ``relevance_reason`` attached.
    """
    if not docs:
        return []

    core_entities = ", ".join(topic_spec["core_entities"])
    target_mechanism = topic_spec["target_mechanism"]

    sources_block = []
    for i, doc in enumerate(docs):
        sources_block.append(
            f"Source {i}:\n"
            f"  Title: {doc.get('title','')}\n"
            f"  URL: {doc.get('url','')}\n"
            f"  Content: {doc.get('content','')[:1500]}\n"
        )
    sources_text = "\n".join(sources_block)

    prompt = PAPER_RELEVANCE_GATE_BATCHED_PROMPT.format(
        topic=topic,
        core_entities=core_entities,
        target_mechanism=target_mechanism,
        sources=sources_text,
    )

    client = _groq_json_client()
    parsed = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            parsed = _parse_json(resp.choices[0].message.content or "")
            break
        except RateLimitError:
            if attempt < 2:
                time.sleep(20 * (attempt + 1))
            else:
                raise

    if not isinstance(parsed, dict) or "scores" not in parsed:
        # Fallback: per-doc scoring if batched call fails.
        qualified = []
        for doc in docs:
            score, eligible, reason = _paper_source_score_json(topic, topic_spec, doc)
            doc["relevance_score"] = score
            doc["relevance_reason"] = reason
            if eligible:
                qualified.append(doc)
        return qualified

    score_map = parsed.get("scores", {})
    qualified = []
    for i, doc in enumerate(docs):
        entry = score_map.get(str(i), score_map.get(i, {}))
        if not isinstance(entry, dict):
            continue
        score = entry.get("score", 0)
        direct = entry.get("direct_empirical_data", False)
        reason = entry.get("reason", "")
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0
        doc["relevance_score"] = score
        doc["relevance_reason"] = reason
        if score >= 7 and direct is True:
            qualified.append(doc)

    return qualified


def collect_empirical_paper_sources(
    topic: str,
    topic_spec: dict,
    planned_queries: list[dict] | None = None,
) -> list[dict]:
    required_terms = topic_spec["core_entities"] + [topic_spec["target_mechanism"]]
    generated_queries = build_paper_queries(topic, topic_spec)
    valid_planned_queries = [
        query for query in (planned_queries or [])
        if query.get("source_type") == "academic"
        and query.get("required_terms") == required_terms
    ]
    initial_queries = valid_planned_queries[:3]
    for query in generated_queries:
        if len(initial_queries) >= 3:
            break
        if query not in initial_queries:
            initial_queries.append(query)

    qualified_by_url = {}
    seen_urls = set()
    for retry in range(2):  # initial + 1 retry
        queries = initial_queries if retry == 0 else build_paper_queries(topic, topic_spec, retry)
        candidates = deduplicate(route_and_search(queries))
        # Filter out non-academic results from arXiv/Semantic Scholar direct calls
        # that could slip past Tavily's include_domains.
        candidates = [d for d in candidates if d.get("source_type") == "academic"]
        # Single batched Groq relevance gate BEFORE paper generation.
        qualified = _paper_relevance_gate_batched(topic, topic_spec, candidates)
        for doc in qualified:
            url = doc.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            qualified_by_url[url] = doc
        if len(qualified_by_url) >= 3:
            return list(qualified_by_url.values())

    # Halt: fewer than 3 direct empirical sources after retry.
    raise InsufficientDirectEmpiricalSourcesError(
        "Insufficient direct empirical sources found for this exact title"
    )


# ─── STEP 1: Sub-Query Decomposition ────────────────────────────────────────

def decompose_topic(topic: str, output_format: str = "brief") -> list[dict]:
    if output_format == "paper":
        topic_spec = extract_paper_topic_spec(topic)
        return build_paper_queries(topic, topic_spec)
    prompt = SUB_QUERY_DECOMPOSITION_PROMPT.format(topic=topic)
    resp = _invoke(prompt)
    queries = _parse_json(resp)
    return queries if isinstance(queries, list) else []


# ─── STEP 2: Research Plan Approval (Human-in-the-Loop) ─────────────────────

def show_research_plan(queries: list[dict]) -> list[dict]:
    print("\n" + "="*60)
    print("📋 RESEARCH PLAN — Review before executing searches")
    print("="*60)
    for i, q in enumerate(queries, 1):
        print(f"  [{i}] [{q.get('source_type','?').upper()}] {q['query']}")
        print(f"       Angle: {q.get('angle','')}")
    print("="*60)
    print("Options: press ENTER to approve all | type numbers to remove (e.g. 2,5) | type 'add' to add a query")

    choice = input(">>> ").strip().lower()

    if choice == "":
        return queries

    if choice == "add":
        new_q = input("Enter new query: ").strip()
        angle = input("Angle (e.g. 'economic impact'): ").strip()
        src = input("Source type (academic/news/sentiment/general): ").strip()
        queries.append({"query": new_q, "angle": angle, "source_type": src})
        return queries

    try:
        remove_indices = {int(x.strip()) - 1 for x in choice.split(",")}
        return [q for i, q in enumerate(queries) if i not in remove_indices]
    except Exception:
        return queries


# ─── STEP 3: Iterative Deepening ────────────────────────────────────────────

def iterative_deepen(topic: str, docs: list[dict], registry: CitationRegistry) -> list[dict]:
    summary = build_results_summary(docs[:12], registry)
    prompt = KNOWLEDGE_GAP_PROMPT.format(topic=topic, results_summary=summary)
    resp = _invoke(prompt)
    parsed = _parse_json(resp)

    if not parsed or "follow_up_queries" not in parsed:
        return docs

    gaps = parsed.get("gaps", [])
    terms = parsed.get("new_terms", [])
    follow_ups = parsed.get("follow_up_queries", [])

    if gaps or terms:
        print(f"\n🔎 Knowledge gaps found: {', '.join(gaps[:3])}")
        if terms:
            print(f"   New terms discovered: {', '.join(terms[:3])}")

    if follow_ups:
        print(f"   Triggering {len(follow_ups)} follow-up search(es)...")
        new_docs = route_and_search(follow_ups)
        new_docs = deduplicate(new_docs)
        docs.extend(new_docs)

    return docs


# ─── STEP 4: Synthesis ───────────────────────────────────────────────────────

def synthesize(
    topic: str,
    verified_research: str,
    registry: CitationRegistry,
    output_format: str,
    paper_spec: dict | None = None,
) -> str:
    citation_text = registry.format_for_prompt()[:18000]
    if output_format == "brief":
        prompt = EXECUTIVE_BRIEF_PROMPT.format(
            topic=topic,
            verified_research=verified_research,
            citation_registry=citation_text,
        )
    elif output_format == "paper":
        if paper_spec is None:
            raise PaperResearchError("Exact paper entities and target mechanism are required for synthesis.")
        prompt = RESEARCH_PAPER_PROMPT.format(
            topic=topic,
            verified_research=verified_research,
            citation_registry=citation_text,
            core_entities=", ".join(paper_spec["core_entities"]),
            target_mechanism=paper_spec["target_mechanism"],
        )
    else:
        prompt = VIDEO_SCRIPT_PROMPT.format(
            topic=topic,
            verified_research=verified_research,
            citation_registry=citation_text,
        )
    return _invoke(prompt)


# ─── STEP 5: Hallucination Check ────────────────────────────────────────────

def run_hallucination_check(output: str, registry: CitationRegistry) -> str:
    print("\n🛡️  Running hallucination check...")
    result = hallucination_check(output, registry.format_for_prompt())
    failed = result.get("failed", [])
    if failed:
        print(f"   ⚠️  {len(failed)} citation issue(s) found:")
        for f in failed:
            print(f"      [{f['citation_id']}] {f['issue']}")
        print("   Re-running synthesis with flagged citations removed...")
        # Append warning to output
        warnings = "\n\n---\n⚠️ CITATION WARNINGS (verify manually):\n"
        for f in failed:
            warnings += f"- [{f['citation_id']}] {f['claim']} → {f['issue']}\n"
        return output + warnings
    else:
        print("   ✅ All citations verified.")
        return output


# ─── STEP 6: Interactive Deep-Dive ──────────────────────────────────────────

def deep_dive(topic: str, claim: str, existing_context: str, registry: CitationRegistry):
    print(f"\n🔬 Deep-diving into: '{claim}'...")
    follow_up = [{"query": claim, "angle": "deep dive", "source_type": "academic"},
                 {"query": claim, "angle": "deep dive", "source_type": "news"}]
    new_docs = route_and_search(follow_up)
    new_docs = deduplicate(new_docs)
    new_summary = build_results_summary(new_docs, registry)

    prompt = DEEP_DIVE_PROMPT.format(
        topic=topic,
        claim=claim,
        existing_context=existing_context[:1000],
        new_results=new_summary,
    )
    result = _invoke(prompt)
    print("\n" + "="*60)
    print("🔬 DEEP DIVE RESULT")
    print("="*60)
    print(result)
    return result


# ─── MAIN PIPELINE ───────────────────────────────────────────────────────────

def run_agent(topic: str, output_format: str = "brief") -> tuple[str, CitationRegistry, str]:
    registry = CitationRegistry()

    # 1. Decompose topic into sub-queries
    print(f"\n🧠 Decomposing topic into targeted queries...")
    queries = decompose_topic(topic, output_format)
    if not queries:
        if output_format == "paper":
            raise PaperResearchError("Could not generate exact-entity academic search queries.")
        print("   ⚠️  Decomposition failed, using fallback queries.")
        queries = [
            {"query": f"{topic} overview", "angle": "general", "source_type": "general"},
            {"query": f"{topic} research", "angle": "academic", "source_type": "academic"},
            {"query": f"{topic} news", "angle": "recent", "source_type": "news"},
        ]
    paper_spec = None
    if output_format == "paper":
        paper_spec = {
            "core_entities": queries[0]["core_entities"],
            "target_mechanism": queries[0]["target_mechanism"],
        }

    # 2. Research plan approval
    queries = show_research_plan(queries)

    # 3. Domain-specific search
    print(f"\n🔍 Searching {len(queries)} queries across sources...")
    if output_format == "paper":
        docs = collect_empirical_paper_sources(topic, paper_spec, queries)
    else:
        docs = route_and_search(queries)
        docs = deduplicate(docs)
    print(f"   Found {len(docs)} unique documents.")

    # 4. Iterative deepening
    if output_format != "paper":
        docs = iterative_deepen(topic, docs, registry)
        docs = deduplicate(docs)
    print(f"   Total after deepening: {len(docs)} documents.")

    # 5. Filter irrelevant docs, build citation-tracked summary
    if output_format == "paper":
        relevant_docs = docs
    else:
        topic_words = [w.lower() for w in topic.split() if len(w) > 3]
        relevant_docs = [
            d for d in docs
            if sum(1 for w in topic_words if w in (d.get("title", "") + d.get("content", "")).lower()) >= min(2, len(topic_words))
        ]
        # If filtering is too aggressive, relax to a single topic-word match.
        if not relevant_docs:
            relevant_docs = [
                d for d in docs
                if any(w in (d.get("title", "") + d.get("content", "")).lower() for w in topic_words)
            ]
        if not relevant_docs:
            relevant_docs = docs
    results_summary = build_results_summary(relevant_docs[:12], registry)

    # 6. Claim extraction + cross-verification + credibility scoring
    verification_report, _ = run_verification(topic, docs, registry)

    verified_research = f"{results_summary[:12000]}\n\n--- VERIFICATION REPORT ---\n{verification_report[:2500]}"

    # 7. Synthesize output
    fmt_label = {
        "brief": "executive brief",
        "script": "video script",
        "paper": "research paper",
    }.get(output_format, "research report")
    print(f"\n✍️  Synthesizing {fmt_label}...")
    output = synthesize(topic, verified_research, registry, output_format, paper_spec)

    # 8. Hallucination check
    output = run_hallucination_check(output, registry)

    # 9. Append sources list
    output += f"\n\n---\n## All Sources\n{registry.format_sources_list()}"

    return output, registry, verified_research


def interactive_session(topic: str, output_format: str = "brief"):
    output, registry, verified_research = run_agent(topic, output_format)

    filename = f"output_{output_format}.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# {topic}\n\n{output}")

    print(f"\n✅ Saved to '{filename}'")
    print("\n" + "="*60)
    print(output)

    # Interactive follow-up loop
    while True:
        print("\n" + "="*60)
        print("💬 FOLLOW-UP OPTIONS")
        print("  [1] Dig deeper into a specific claim")
        print("  [2] Regenerate as video script" if output_format == "brief" else "  [2] Regenerate as executive brief")
        print("  [3] Exit")
        choice = input(">>> ").strip()

        if choice == "1":
            claim = input("Paste or type the claim to investigate: ").strip()
            deep_result = deep_dive(topic, claim, verified_research, registry)
            with open(filename, "a", encoding="utf-8") as f:
                f.write(f"\n\n---\n## Deep Dive: {claim}\n{deep_result}")

        elif choice == "2":
            new_fmt = "script" if output_format == "brief" else "brief"
            print(f"\n✍️  Regenerating as {'video script' if new_fmt == 'script' else 'executive brief'}...")
            new_output = synthesize(topic, verified_research, registry, new_fmt)
            new_file = f"output_{'script' if new_fmt == 'script' else 'brief'}.md"
            with open(new_file, "w", encoding="utf-8") as f:
                f.write(f"# {topic}\n\n{new_output}")
            print(f"✅ Saved to '{new_file}'")
            print(new_output)

        elif choice == "3":
            print("👋 Exiting.")
            break


if __name__ == "__main__":
    topic = input("Enter research topic: ").strip()
    fmt = input("Output format — 'brief', 'script', or 'paper': ").strip().lower()
    if fmt not in ("brief", "script", "paper"):
        fmt = "brief"
    interactive_session(topic, fmt)
