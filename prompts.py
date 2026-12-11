SUB_QUERY_DECOMPOSITION_PROMPT = """
You are a research strategist. Break the following broad topic into 5 targeted search queries covering distinct angles.

Topic: "{topic}"

Required angles:
1. Historical context and background
2. Core phenomenon, systems, or mechanisms
3. Empirical evidence, datasets or benchmarks, methods, and measurable outcomes
4. Comparisons, limitations, conflicts, and validity threats
5. Current developments and future implications

Adapt terminology to the topic. For example, a code-generation topic must include prompt strategies, code-quality or execution metrics, baseline comparisons, benchmarks, and empirical study designs. Do not add code-generation-specific terms unless they are relevant to "{topic}".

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
1. Knowledge gaps — important sub-topics not yet covered, including:
   - definitions and theoretical or technical foundations
   - study designs and data sources
   - baselines or comparison methods
   - quantitative outcomes and evaluation metrics
   - limitations, conflicts, validity threats, and future work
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

CRITICAL: Only analyze claims that are directly relevant to "{topic}". Discard any claims that are clearly about a different, unrelated topic.

Claims with source IDs:
{claims}

Tasks:
1. CONSENSUS: Claims about "{topic}" corroborated by 2+ independent sources (list source IDs)
2. CONFLICTS: Claims about "{topic}" where sources explicitly disagree — quote both sides verbatim with source IDs
3. UNVERIFIED: Claims about "{topic}" appearing in only one source with no corroboration
4. DISCARDED: Claims that are off-topic and not related to "{topic}" at all

Format conflicts as: "Source [X] states '...' whereas Source [Y] states '...'"

Return structured markdown with these four sections.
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

CRITICAL RULES:
- Use ONLY information explicitly present in the sources below. Do NOT use your training knowledge.
- If a source is about a completely different topic, IGNORE it entirely.
- If you do not have enough information for a section, write "Insufficient source data for this section" — do not invent content.
- Every factual claim MUST have an inline citation [N]. No citation = do not include the claim.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Required format — write every section in full detail:

## Abstract
A standalone 150-200 word summary covering: background, objective, key findings, and main conclusion. Only from sources.

## Keywords
4-6 specific terms from the sources, comma-separated.

## Introduction
Establish context (2-3 paragraphs): what is known per the sources, what gap exists, what this brief addresses. Cite all claims [N].

## Key Findings
Present each major finding with full detail — include statistics, percentages, sample sizes, dates where available from sources. Every finding must cite [N].

## Methodology Overview
How was evidence gathered in the cited studies? Study designs, data sources, analytical approaches mentioned in sources.

## Discussion
Interpret the findings from sources only. Compare what different sources say. Note limitations mentioned in the sources.

## Conflicting Perspectives
Where sources disagree, quote both sides verbatim with citations. If no conflicts found, state that.

## Conclusion & Implications
Main takeaway and practical significance — based only on source content.

## Open Questions
What do the sources identify as unresolved or needing further research?

## References
[1] Title — URL
[2] Title — URL
...

Minimum 600 words. Be factual. Never invent citations or content.
"""

VIDEO_SCRIPT_PROMPT = """
You are a professional scriptwriter. Adapt the verified research on "{topic}" into a detailed video script.

CRITICAL RULES:
- Use ONLY information explicitly present in the sources below. Do NOT use your training knowledge.
- If a source is about a completely different topic, IGNORE it entirely.
- Every major claim must attribute a named source. No source = do not include the claim.

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Required format:
[HOOK] (15 sec) — Provocative question or surprising statistic from a named source
[INTRO] — What this video covers and why it matters now (30 sec)
[SECTION 1: Background & Context] — Historical context from sources. Cite as "According to [source name]"
[SECTION 2: How It Works] — Technical mechanics from sources. Include [VISUAL: ...] cues
[SECTION 3: Key Findings] — Main insights with specific data points from sources
[SECTION 4: Controversy & Debate] — Present conflicting views from sources, quote both sides
[SECTION 5: Real-World Impact] — Applications and implications from sources
[OUTRO] — Key takeaway, open questions, call to action

Spoken-word style. Attribute every major claim to a named source. Target 5-6 minutes.
"""

RESEARCH_PAPER_PROMPT = """
You are an academic research writer. Write a full structured research paper on "{topic}" using ONLY the verified research and sources below.

CRITICAL RULES:
- Use ONLY information explicitly present in the sources below. Do NOT use your training knowledge.
- If a source is about a completely different topic (e.g. unrelated physics, unrelated software), IGNORE it entirely.
- If you do not have enough source data for a section, write "Insufficient source data" — do not invent content.
- Every factual claim MUST have an inline citation [N]. No citation = do not include the claim.

COMPLETENESS REQUIREMENT:
- Cover the topic's core phenomenon, not only its general context.
- Include the relevant technical mechanisms and evaluation approach.
- When empirical studies are available, report tasks or populations, datasets or benchmarks, baselines, sample sizes, evaluation metrics, and quantitative outcomes.
- Distinguish source-reported findings from the paper's interpretation.
- Compare findings across sources and explain agreement, disagreement, and limitations.
- For software or engineering topics, include observable outcomes when the sources provide them, such as correctness, pass rates, execution results, latency, cost, usability, maintainability, or developer productivity.
- Do not fabricate a literature review, experiment, metric, table, or result. If evidence is unavailable, write "Insufficient source data."

Verified Research & Citations:
{verified_research}

Citation Registry:
{citation_registry}

Write every section in full — do not skip or abbreviate:

# {topic}

## Abstract
150-250 words. Cover: background, objective, methods from cited studies, key results, main conclusion. Sources only.

## Keywords
5-6 specific academic terms from the sources, comma-separated.

## 1. Introduction
- Background and context per the sources (what is already known)
- Research gap identified in the sources
- Objective or research question this paper addresses
- Brief overview of structure
Cite all claims inline [N].

## 2. Methodology
- Study designs used in the cited sources (RCT, cohort, meta-analysis, systematic review, etc.)
- Data sources, databases, or materials described in sources
- Analytical or statistical techniques mentioned in sources
- Inclusion/exclusion criteria noted in sources

## 3. Results
- Present findings from sources objectively with specific numbers, percentages, p-values, effect sizes
- Sub-sections for distinct findings
- Every result must cite its source [N]
- Do not interpret — only report what sources found

## 4. Discussion
- Interpret results using only source content
- Compare what different sources say about the same topic
- Explain agreements and contradictions between sources
- Limitations mentioned in the sources
- Future research directions suggested by sources

## 5. Conclusion
- Main finding in 2-3 sentences from sources
- Broader significance and practical implications per sources

## Acknowledgments
Data sourced from: arXiv, Semantic Scholar, news outlets, and community discussions.

## References
[1] Title — URL
[2] Title — URL
...

Minimum 800 words. Academic tone. Never invent data or citations.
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
