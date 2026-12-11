SUB_QUERY_DECOMPOSITION_PROMPT = """
You are a research strategist. Break the following broad topic into 7-10 targeted search queries that cover distinct angles.

Topic: "{topic}"

Required angles to cover (use all that apply):
- Historical context & origins
- Technical mechanics & how it works
- Recent developments (last 12 months)
- Controversies & criticisms
- Real-world applications & case studies
- Expert consensus vs. dissenting views
- Future outlook & open questions

Return ONLY a JSON array of objects, each with:
- "query": the search string
- "angle": which angle it covers
- "source_type": one of ["academic", "news", "sentiment", "general"]

Example:
[{{"query": "...", "angle": "...", "source_type": "academic"}}]
"""

KNOWLEDGE_GAP_PROMPT = """
You are a research analyst reviewing initial search results on "{topic}".

Results so far:
{results_summary}

Identify:
1. Knowledge gaps — important sub-topics not yet covered
2. New terminology — technical terms found that need deeper investigation
3. Follow-up queries — 2-3 specific searches to fill the gaps

Return JSON:
{{
  "gaps": ["gap1", "gap2"],
  "new_terms": ["term1", "term2"],
  "follow_up_queries": [{{"query": "...", "angle": "...", "source_type": "..."}}]
}}
"""

CLAIM_EXTRACTION_PROMPT = """
Extract all specific factual claims from the following text. Focus on statistics, dates, causal statements, and quantitative findings.

Source ID: {source_id}
Source URL: {url}
Text: {text}

Return JSON array:
[{{"claim": "exact claim text", "type": "statistic|date|causal|finding", "source_id": "{source_id}"}}]
"""

CREDIBILITY_SCORE_PROMPT = """
Score the credibility of this source on a scale of 1-10.

URL: {url}
Title: {title}
Content snippet: {snippet}

Scoring criteria:
- Peer-reviewed journal / official documentation: 8-10
- Established news outlet / government site: 6-8
- Industry blog with named author & citations: 4-6
- Anonymous forum post / unverified blog: 1-3

Return JSON: {{"score": <number>, "reason": "<one sentence>"}}
"""

CROSS_VERIFY_PROMPT = """
You are a critical fact-checker analyzing claims about "{topic}".

Claims with source IDs:
{claims}

Tasks:
1. CONSENSUS: Claims corroborated by 2+ independent sources (list source IDs)
2. CONFLICTS: Claims where sources explicitly disagree — quote both sides verbatim with source IDs
3. UNVERIFIED: Claims appearing in only one source with no corroboration

Format conflicts as: "Source [X] states '...' whereas Source [Y] states '...'"

Return structured markdown with these three sections.
"""

HALLUCINATION_CHECK_PROMPT = """
You are a strict fact auditor. Review the following output and verify every inline citation.

Output to audit:
{output}

Citation registry (source ID → URL → key quotes):
{citation_registry}

For each inline citation [N] in the output:
1. Check if the claim it supports is actually present in the cited source
2. Flag any citation where the source does NOT support the claim

Return JSON:
{{
  "passed": [list of citation IDs that are valid],
  "failed": [{{"citation_id": N, "claim": "...", "issue": "source does not support this"}}]
}}
"""

EXECUTIVE_BRIEF_PROMPT = """
You are an expert research analyst. Write an executive brief on "{topic}" using ONLY the verified research below.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Required format:
## TL;DR
(2-3 sentences max)

## Key Findings
- Finding 1 [1][2]
- Finding 2 [3]
(every bullet must have at least one inline citation)

## Evidence Breakdown
For each key finding: methodology used, sample size if applicable, confidence level

## Conflicting Perspectives
(quote conflicts verbatim with citations, do not average them out)

## Open Questions
(what remains unresolved or under-researched)

## Sources
[1] Title — URL
[2] Title — URL
...

Keep under 800 words. Be factual. Never invent citations.
"""

VIDEO_SCRIPT_PROMPT = """
You are a professional scriptwriter. Adapt the verified research on "{topic}" into a video script.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Required format:
[HOOK] (15 sec) — Provocative question or surprising statistic with source
[INTRO] — What this video covers and why it matters now
[SECTION 1: Context] — Background, cite as "According to [source name]"
[SECTION 2: Key Finding] — Main insight, evidence, B-roll cue: [VISUAL: ...]
[SECTION 3: Controversy] — Present conflicting views fairly, name both sides
[SECTION 4: Implications] — So what? Real-world impact
[OUTRO] — Key takeaway + call to action

Spoken-word style. Attribute every major claim to a named source. Target 4-5 minutes.
"""

DEEP_DIVE_PROMPT = """
The user wants to dig deeper into a specific claim from the research on "{topic}".

Claim to investigate: "{claim}"

Existing context:
{existing_context}

New search results on this specific claim:
{new_results}

Provide:
1. Deeper explanation of this specific claim
2. Additional evidence found (with source IDs)
3. Any nuance or caveats not in the original research
4. Updated verdict: SUPPORTED / PARTIALLY SUPPORTED / CONTRADICTED / INSUFFICIENT EVIDENCE

Cite every statement with [source_id].
"""
