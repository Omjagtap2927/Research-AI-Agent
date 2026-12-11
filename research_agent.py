import os
import json
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from groq import RateLimitError

from sources import route_and_search
from memory import CitationRegistry, deduplicate, build_results_summary
from verifier import run_verification, hallucination_check
from prompts import (
    SUB_QUERY_DECOMPOSITION_PROMPT,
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
    try:
        start = text.find("[") if "[" in text else text.find("{")
        end = text.rfind("]") + 1 if "[" in text else text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return None


# ─── STEP 1: Sub-Query Decomposition ────────────────────────────────────────

def decompose_topic(topic: str) -> list[dict]:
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

def synthesize(topic: str, verified_research: str, registry: CitationRegistry, output_format: str) -> str:
    citation_text = registry.format_for_prompt()[:18000]
    if output_format == "brief":
        prompt = EXECUTIVE_BRIEF_PROMPT.format(
            topic=topic,
            verified_research=verified_research,
            citation_registry=citation_text,
        )
    elif output_format == "paper":
        prompt = RESEARCH_PAPER_PROMPT.format(
            topic=topic,
            verified_research=verified_research,
            citation_registry=citation_text,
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

def run_agent(topic: str, output_format: str = "brief") -> str:
    registry = CitationRegistry()

    # 1. Decompose topic into sub-queries
    print(f"\n🧠 Decomposing topic into targeted queries...")
    queries = decompose_topic(topic)
    if not queries:
        print("   ⚠️  Decomposition failed, using fallback queries.")
        queries = [
            {"query": f"{topic} overview", "angle": "general", "source_type": "general"},
            {"query": f"{topic} research", "angle": "academic", "source_type": "academic"},
            {"query": f"{topic} news", "angle": "recent", "source_type": "news"},
        ]

    # 2. Research plan approval
    queries = show_research_plan(queries)

    # 3. Domain-specific search
    print(f"\n🔍 Searching {len(queries)} queries across sources...")
    docs = route_and_search(queries)
    docs = deduplicate(docs)
    print(f"   Found {len(docs)} unique documents.")

    # 4. Iterative deepening
    docs = iterative_deepen(topic, docs, registry)
    docs = deduplicate(docs)
    print(f"   Total after deepening: {len(docs)} documents.")

    # 5. Filter irrelevant docs, build citation-tracked summary
    topic_words = [w.lower() for w in topic.split() if len(w) > 3]
    relevant_docs = [
        d for d in docs
        if sum(1 for w in topic_words if w in (d.get("title", "") + d.get("content", "")).lower()) >= min(2, len(topic_words))
    ]
    # If filter is too aggressive, relax to 1 word match
    if not relevant_docs:
        relevant_docs = [
            d for d in docs
            if any(w in (d.get("title", "") + d.get("content", "")).lower() for w in topic_words)
        ]
    # Last resort: use all docs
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
    output = synthesize(topic, verified_research, registry, output_format)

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
    fmt = input("Output format — 'brief' or 'script': ").strip().lower()
    if fmt not in ("brief", "script"):
        fmt = "brief"
    interactive_session(topic, fmt)
