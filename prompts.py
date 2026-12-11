SUB_QUERY_DECOMPOSITION_PROMPT = """
You are a research strategist. Break the following broad topic into 5 targeted search queries covering distinct angles.

Topic: "{topic}"

Angles to cover: historical context & background, technical mechanisms & methodology, recent developments (last 2 years), controversies & limitations, future directions & implications.

Return ONLY a JSON array of objects, each with:
- "query": the search string (be specific, use academic terminology)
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
You are an expert research analyst. Write a comprehensive executive brief on "{topic}" using ONLY the verified research below.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Required format — write every section in full detail:

## Abstract
A standalone 150-200 word summary covering: background, objective, key findings, and main conclusion.

## Keywords
4-6 specific terms separated by commas.

## Introduction
Establish context (2-3 paragraphs): what is known, what the research gap is, and what this brief addresses. Cite sources inline [N].

## Key Findings
Present each major finding with full detail — include statistics, percentages, sample sizes, dates where available. Every finding must have at least one inline citation [N].

## Methodology Overview
How was the evidence gathered? What study designs, data sources, or analytical approaches were used across the cited sources?

## Discussion
Interpret the findings. How do they answer the research question? Compare with prior work. Note limitations of the evidence.

## Conflicting Perspectives
Where sources disagree, quote both sides verbatim with citations. Do not average out conflicts.

## Conclusion & Implications
Main takeaway and practical significance. What should practitioners, policymakers, or researchers do with this information?

## Open Questions
What remains unresolved, under-researched, or contested?

## References
[1] Title — URL
[2] Title — URL
...

Be thorough and factual. Never invent citations. Minimum 600 words.
"""

VIDEO_SCRIPT_PROMPT = """
You are a professional scriptwriter. Adapt the verified research on "{topic}" into a detailed video script.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Required format:
[HOOK] (15 sec) — Provocative question or surprising statistic with source name
[INTRO] — What this video covers and why it matters now (30 sec)
[SECTION 1: Background & Context] — Historical context, how we got here. Cite as "According to [source name]"
[SECTION 2: How It Works] — Technical mechanics explained simply. Include [VISUAL: ...] cues
[SECTION 3: Key Findings] — Main insights with specific data points, statistics, named sources
[SECTION 4: Controversy & Debate] — Present conflicting views fairly, quote both sides
[SECTION 5: Real-World Impact] — Applications, case studies, who is affected and how
[OUTRO] — Key takeaway, open questions, call to action

Spoken-word style. Attribute every major claim to a named source. Target 5-6 minutes.
"""

RESEARCH_PAPER_PROMPT = """
You are an academic research writer. Write a full structured research paper on "{topic}" using ONLY the verified research and sources below.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Write every section in full — do not skip or abbreviate any section:

# {topic}

## Abstract
150-250 words. Cover: background, objective, methods used in cited studies, key results, main conclusion.

## Keywords
5-6 specific academic terms, comma-separated.

## 1. Introduction
- Background and context of the topic (what is already known)
- Identification of the research gap
- Statement of the research objective or question
- Brief overview of the paper structure
Cite all claims inline [N].

## 2. Methodology
- Study designs used across the cited sources (RCT, cohort, meta-analysis, etc.)
- Data sources, databases, or materials used
- Analytical or statistical techniques mentioned
- Any inclusion/exclusion criteria noted in the sources

## 3. Results
- Present findings objectively with specific numbers, percentages, p-values, effect sizes where available
- Use sub-sections for distinct findings
- Every result must cite its source [N]
- Do not interpret here — just report what the sources found

## 4. Discussion
- Interpret what the results mean in context
- Compare findings with prior literature cited
- Explain agreements and contradictions between sources
- Note limitations of the evidence base
- Suggest directions for future research

## 5. Conclusion
- Summarize the main finding in 2-3 sentences
- State the broader significance and practical implications

## Acknowledgments
Note the data sources used: arXiv, Semantic Scholar, news sources, community discussions.

## References
List every cited source:
[1] Title — URL
[2] Title — URL
...

Be thorough, factual, and academic in tone. Never invent data or citations. Minimum 800 words.
"""

DEEP_DIVE_PROMPT = """
The user wants to dig deeper into a specific claim from the research on "{topic}".

Claim to investigate: "{claim}"

Existing context:
{existing_context}

New search results on this specific claim:
{new_results}

Provide a detailed analysis:
1. Full explanation of this claim with supporting evidence [N]
2. Methodology behind the evidence (how was this determined?)
3. Quantitative details — statistics, sample sizes, dates if available
4. Nuance and caveats not in the original research
5. Conflicting evidence if any exists
6. Updated verdict: SUPPORTED / PARTIALLY SUPPORTED / CONTRADICTED / INSUFFICIENT EVIDENCE

Cite every statement with [source_id].
"""
