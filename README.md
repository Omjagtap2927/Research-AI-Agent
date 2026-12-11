# 🔬 Research AI Agent

> Enter any topic. Get a fully cited, fact-checked executive brief or video script — sourced from academic papers, news, Reddit, and Hacker News — in minutes.

**Live Demo → ([https://research-ai-agent.streamlit.app](https://research-ai-by-omj.streamlit.app/))**

---

## What It Does

Most AI tools just summarize what they already know. This agent actually **goes out and searches** — across 5 different source types — then cross-verifies every claim before writing anything.

You type a topic like *"Drug Discovery and Pharmacovigilance"* and it:

1. Breaks it into 5 targeted search queries across different angles
2. Shows you the plan — you can edit, remove, or add queries before it searches
3. Searches arXiv, Semantic Scholar, news sites, Reddit, and Hacker News simultaneously
4. Detects knowledge gaps and runs follow-up searches automatically
5. Scores every source for credibility (1–10 scale)
6. Extracts factual claims and cross-verifies them across sources
7. Flags conflicts where sources disagree — quotes both sides verbatim
8. Writes an executive brief or video script with inline citations
9. Runs a hallucination check — verifies every `[N]` citation actually supports its claim
10. Lets you deep-dive into any specific claim with fresh searches

---

## How It Works — Pipeline

```
Topic Input
    │
    ▼
🧠 Decompose          → LLM breaks topic into 5 targeted queries (academic / news / sentiment / general)
    │
    ▼
📋 Plan Approval      → You review, edit, remove, or add queries (human-in-the-loop)
    │
    ▼
🔍 Multi-Source Search → arXiv + Semantic Scholar + Tavily News + Reddit + Hacker News
    │
    ▼
🔎 Iterative Deepening → LLM reads results, finds gaps, triggers 2-3 follow-up searches
    │
    ▼
⚖️  Verify             → Credibility scoring + claim extraction + cross-verification
    │
    ▼
✍️  Synthesize         → LLM writes Executive Brief or Video Script with inline citations
    │
    ▼
🛡️  Hallucination Check → Every citation [N] verified against actual source content
    │
    ▼
✅ Output              → Download as Markdown, export as PDF, or send via email
```

---

## Architecture — File by File

### `app.py` — Streamlit UI
The entire web interface. Manages a state machine across 7 stages: `input → plan → searching → verifying → synthesizing → done`. Each stage renders its own UI and transitions automatically. Reads API keys from Streamlit Cloud secrets at startup.

### `research_agent.py` — Main Pipeline
Orchestrates the full research flow:
- `decompose_topic()` — sends topic to LLM, gets back 5 structured queries as JSON
- `iterative_deepen()` — reads initial results, asks LLM what's missing, fires follow-up searches
- `synthesize()` — formats verified research into executive brief or video script
- `deep_dive()` — takes a specific claim, searches fresh, returns deeper analysis
- `_invoke()` — shared LLM call wrapper with **automatic retry + exponential backoff** on rate limit errors

### `verifier.py` — Fact Checking Engine
- `score_credibility()` — scores each source 1–10 using domain base scores (arXiv=9, Reddit=3) blended with LLM judgment
- `extract_claims()` — pulls specific factual claims (statistics, dates, causal statements) from each source
- `cross_verify()` — sends all claims to LLM, gets back CONSENSUS / CONFLICTS / UNVERIFIED sections
- `hallucination_check()` — audits every inline citation in the final output against actual source content

### `sources.py` — Multi-Source Discovery
Routes each query to the right API based on `source_type`:

| Source Type | APIs Used | What It Finds |
|---|---|---|
| `academic` | arXiv API + Semantic Scholar API | Peer-reviewed papers, abstracts |
| `news` | Tavily Search (news mode) | Recent news articles |
| `sentiment` | Tavily (reddit.com scoped) + HN Algolia | Community discussion, opinions |
| `general` | Tavily Search (advanced) | General web results |

### `memory.py` — Citation Registry
- `CitationRegistry` — assigns sequential IDs `[1], [2], [3]...` to every document, deduplicates by URL
- `deduplicate()` — removes duplicate docs by URL and MD5 content hash
- `build_results_summary()` — formats docs into a compact string for LLM prompts (200 chars per doc)

### `prompts.py` — All LLM Prompts
9 prompt templates, each engineered for a specific task:
- `SUB_QUERY_DECOMPOSITION_PROMPT` — returns structured JSON array of queries
- `KNOWLEDGE_GAP_PROMPT` — returns JSON with gaps, new terms, follow-up queries
- `CLAIM_EXTRACTION_PROMPT` — returns JSON array of typed claims
- `CREDIBILITY_SCORE_PROMPT` — returns JSON score + reason
- `CROSS_VERIFY_PROMPT` — returns markdown with CONSENSUS / CONFLICTS / UNVERIFIED
- `HALLUCINATION_CHECK_PROMPT` — returns JSON with passed/failed citation IDs
- `EXECUTIVE_BRIEF_PROMPT` — structured brief with TL;DR, Key Findings, Evidence, Conflicts, Open Questions
- `VIDEO_SCRIPT_PROMPT` — HOOK → INTRO → SECTIONS → OUTRO format
- `DEEP_DIVE_PROMPT` — returns verdict: SUPPORTED / PARTIALLY SUPPORTED / CONTRADICTED

### `pdf_generator.py` — PDF Export
ReportLab-based PDF with dark header banner, styled body, and footer. Addressed to the recipient by name.

### `email_sender.py` — Email Delivery
Gmail SMTP with HTML email body + PDF attachment. Uses App Password (not your main Gmail password).

---

## Why It Works

**Problem with regular LLMs:** They hallucinate, have a knowledge cutoff, and can't tell you where a claim came from.

**What this agent does differently:**

- **Real-time search** — every run fetches live data, no knowledge cutoff
- **Source diversity** — academic papers + news + community sentiment gives a 360° view
- **Claim-level verification** — doesn't just summarize, it extracts individual claims and checks if multiple sources agree
- **Conflict surfacing** — when sources disagree, it quotes both sides verbatim instead of averaging them out
- **Citation grounding** — every sentence in the output has a `[N]` citation that was verified to actually support that claim
- **Human-in-the-loop** — you approve the research plan before any searches run

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Groq API — `qwen/qwen3.8-27b` (free tier) |
| Web Search | Tavily Search API (free tier) |
| Academic Search | arXiv API + Semantic Scholar API (both free) |
| Community Search | Reddit via Tavily + Hacker News Algolia API |
| UI | Streamlit |
| PDF | ReportLab |
| Email | Gmail SMTP |
| Orchestration | LangChain |

---

## Setup

### 1. Clone
```bash
git clone https://github.com/Omjagtap2927/Research-AI-Agent.git
cd Research-AI-Agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add API keys
```bash
cp .env.example .env
```

Edit `.env`:
```
GROQ_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
GMAIL_ADDRESS=you@gmail.com
GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
```

Get your keys:
- **Groq** (free) → [console.groq.com](https://console.groq.com)
- **Tavily** (free) → [app.tavily.com](https://app.tavily.com)
- **Gmail App Password** → myaccount.google.com → Security → 2-Step Verification → App Passwords

### 4. Run
```bash
py -m streamlit run app.py
```

---

## Deploy to Streamlit Cloud

1. Push your code to GitHub (`.env` is gitignored — never pushed)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → select `app.py`
4. Go to **Settings → Secrets** and paste:

```toml
GROQ_API_KEY = "your_key"
TAVILY_API_KEY = "your_key"
GMAIL_ADDRESS = "you@gmail.com"
GMAIL_APP_PASSWORD = "xxxx xxxx xxxx xxxx"
```

5. Deploy — secrets are encrypted and never visible to users

---

## Groq Free Tier Limits

The free Groq tier has rate limits. The agent handles this automatically:

- Max **5 queries** per research run (reduced from 10 to stay within limits)
- **Retry with backoff** — if rate limited, waits 20s and retries up to 3 times
- Top **12 docs** used for verification and synthesis
- Content summarized to **1,200 chars/doc** and citation details expanded for research papers

If you hit limits frequently, wait 1 minute and try again, or upgrade to a paid Groq plan.

---

## Project Structure

```
research-ai-agent/
├── app.py                  # Streamlit UI — 7-stage pipeline
├── research_agent.py       # Main pipeline orchestration
├── verifier.py             # Credibility scoring + claim verification
├── sources.py              # Multi-source search routing
├── memory.py               # Citation registry + deduplication
├── prompts.py              # All 9 LLM prompt templates
├── pdf_generator.py        # ReportLab PDF export
├── email_sender.py         # Gmail SMTP delivery
├── requirements.txt        # Python dependencies
├── .env.example            # API key template (copy to .env)
└── .gitignore              # Blocks .env and secrets.toml
```

---

## Example Topics

- Artificial Intelligence in Healthcare
- CRISPR Gene Editing
- Quantum Computing
- Drug Discovery and Pharmacovigilance
- Climate Change Technology
- Blockchain in Finance
- Space Colonization
- Large Language Model Safety
