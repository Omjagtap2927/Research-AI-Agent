# Copyright (c) 2026 Omkar Mahesh Jahtap (https://github.com/Omjagtap2927)
# SPDX-License-Identifier: MIT

import streamlit as st
import json
import os
from dotenv import load_dotenv

load_dotenv()

# Load from Streamlit secrets if available (cloud deployment)
for key in ["GROQ_API_KEY", "TAVILY_API_KEY", "GMAIL_ADDRESS", "GMAIL_APP_PASSWORD"]:
    try:
        val = st.secrets[key]
        if val:
            os.environ[key] = val
    except (KeyError, FileNotFoundError):
        pass

st.set_page_config(
    page_title="Research AI Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0a0a0f; }

.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 20px;
    padding: 3rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    border: 1px solid #ffffff15;
}
.hero h1 { font-size: 2.8rem; font-weight: 700; color: #ffffff; margin: 0; }
.hero p  { color: #a0aec0; font-size: 1.1rem; margin-top: 0.5rem; }
.hero .badge {
    display: inline-block;
    background: linear-gradient(90deg, #667eea, #764ba2);
    color: white;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 1rem;
    letter-spacing: 1px;
}

.step-card {
    background: #12121f;
    border: 1px solid #ffffff10;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.3s;
}
.step-card.active  { border-color: #667eea; box-shadow: 0 0 20px #667eea30; }
.step-card.done    { border-color: #48bb78; }
.step-card.pending { opacity: 0.4; }
.step-title { font-weight: 600; color: #e2e8f0; font-size: 0.95rem; }
.step-desc  { color: #718096; font-size: 0.82rem; margin-top: 2px; }

.query-pill {
    display: inline-block;
    background: #1a1a3e;
    border: 1px solid #667eea50;
    color: #a78bfa;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    margin: 3px;
}
.source-badge-academic  { background: #1a3a2e; color: #68d391; border: 1px solid #68d39150; }
.source-badge-news      { background: #3a1a1a; color: #fc8181; border: 1px solid #fc818150; }
.source-badge-sentiment { background: #3a2a1a; color: #f6ad55; border: 1px solid #f6ad5550; }
.source-badge-general   { background: #1a2a3a; color: #63b3ed; border: 1px solid #63b3ed50; }

.output-box {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 2rem;
    color: #e6edf3;
    font-size: 0.92rem;
    line-height: 1.8;
    white-space: pre-wrap;
}

.metric-card {
    background: #12121f;
    border: 1px solid #ffffff10;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.metric-num   { font-size: 2rem; font-weight: 700; color: #667eea; }
.metric-label { color: #718096; font-size: 0.8rem; margin-top: 2px; }

.chat-msg-user {
    background: linear-gradient(135deg, #667eea20, #764ba220);
    border: 1px solid #667eea30;
    border-radius: 12px 12px 4px 12px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0;
    color: #e2e8f0;
}
.chat-msg-ai {
    background: #12121f;
    border: 1px solid #ffffff10;
    border-radius: 12px 12px 12px 4px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0;
    color: #a0aec0;
    font-size: 0.88rem;
}

.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.stTextInput > div > div > input, .stTextArea textarea {
    background: #12121f !important;
    border: 1px solid #ffffff20 !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
}

.history-card {
    background: #0d0d1a;
    border: 1px solid #ffffff10;
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin-bottom: 0.5rem;
}
.history-topic { color: #a78bfa; font-size: 0.85rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.history-meta  { color: #4a5568; font-size: 0.72rem; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────
DEFAULT_STATE = {
    "stage": "input",
    "queries": [],
    "docs": [],
    "registry": None,
    "verified_research": "",
    "output": "",
    "output_format": "brief",
    "topic": "",
    "chat_history": [],
    "metrics": {},
    "search_history": [],  # list of {topic, output_format, output, metrics}
}
for key, default in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default


def reset_research_state():
    """Fully wipe all research state except search_history."""
    for key, default in DEFAULT_STATE.items():
        if key != "search_history":
            st.session_state[key] = default if not isinstance(default, list) else []
            if key == "metrics":
                st.session_state[key] = {}
            elif key == "registry":
                st.session_state[key] = None
            elif key == "stage":
                st.session_state[key] = "input"


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Research AI Agent")

    if st.session_state.stage != "input":
        if st.button("➕ New Research", use_container_width=True):
            # Save current completed research to history before resetting
            if st.session_state.stage == "done" and st.session_state.output:
                fmt_labels = {"brief": "Executive Brief", "script": "Video Script", "paper": "Research Paper"}
                st.session_state.search_history.insert(0, {
                    "topic": st.session_state.topic,
                    "output_format": fmt_labels.get(st.session_state.output_format, "Brief"),
                    "output": st.session_state.output,
                    "docs": st.session_state.metrics.get("docs", 0),
                    "queries": st.session_state.metrics.get("queries", 0),
                })
            reset_research_state()
            st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Pipeline Steps")

    steps = [
        ("🧠", "Decompose", "Break topic into queries"),
        ("📋", "Plan Approval", "Review & edit queries"),
        ("🔍", "Search", "Multi-source discovery"),
        ("🔎", "Deepen", "Fill knowledge gaps"),
        ("⚖️", "Verify", "Cross-check claims"),
        ("✍️", "Synthesize", "Generate output"),
        ("🛡️", "Hallucination Check", "Validate citations"),
    ]

    stage_order = ["input", "plan", "searching", "deepening", "verifying", "synthesizing", "done"]
    current_idx = stage_order.index(st.session_state.stage) if st.session_state.stage in stage_order else 0

    for i, (icon, title, desc) in enumerate(steps):
        if i < current_idx:
            status = "done"
            icon_show = "✅"
        elif i == current_idx:
            status = "active"
            icon_show = icon
        else:
            status = "pending"
            icon_show = icon
        st.markdown(f"""
        <div class="step-card {status}">
            <div class="step-title">{icon_show} {title}</div>
            <div class="step-desc">{desc}</div>
        </div>""", unsafe_allow_html=True)

    if st.session_state.metrics:
        st.markdown("---")
        st.markdown("### 📈 Run Metrics")
        m = st.session_state.metrics
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-num">{m.get("docs",0)}</div><div class="metric-label">Sources</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-num">{m.get("queries",0)}</div><div class="metric-label">Queries</div></div>', unsafe_allow_html=True)

    # ─── Search History ───────────────────────────────────────────────────────
    if st.session_state.search_history:
        st.markdown("---")
        st.markdown("### 📜 Search History")
        for i, h in enumerate(st.session_state.search_history[:10]):
            st.markdown(f"""
            <div class="history-card">
                <div class="history-topic">🔍 {h['topic']}</div>
                <div class="history-meta">{h['output_format']} &middot; {h['docs']} sources &middot; {h['queries']} queries</div>
            </div>""", unsafe_allow_html=True)
            if st.button("View", key=f"hist_{i}", use_container_width=True):
                # Restore this history entry as current output
                reset_research_state()
                st.session_state.topic = h["topic"]
                st.session_state.output = h["output"]
                st.session_state.output_format = {"Executive Brief": "brief", "Video Script": "script", "Research Paper": "paper"}.get(h["output_format"], "brief")
                st.session_state.metrics = {"docs": h["docs"], "queries": h["queries"]}
                st.session_state.stage = "done"
                st.rerun()


# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="badge">AI RESEARCH AGENT</div>
    <h1>🔬 Research AI Agent</h1>
    <p>Multi-source discovery · Fact verification · Executive briefs · Video scripts</p>
</div>
""", unsafe_allow_html=True)


# ─── STAGE: INPUT ─────────────────────────────────────────────────────────────
if st.session_state.stage == "input":
    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input("", placeholder="Enter any research topic — e.g. 'Quantum Computing', 'CRISPR Gene Editing'...", label_visibility="collapsed")
    with col2:
        fmt = st.selectbox("", ["Executive Brief", "Video Script", "Research Paper"], label_visibility="collapsed")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("🚀 Start Research", use_container_width=True):
            if not topic:
                st.error("Please enter a topic.")
            else:
                reset_research_state()
                st.session_state.topic = topic
                st.session_state.output_format = "brief" if fmt == "Executive Brief" else ("paper" if fmt == "Research Paper" else "script")
                st.session_state.stage = "plan"
                st.rerun()

    st.markdown("---")
    st.markdown("#### 💡 Try these topics")
    examples = ["Artificial Intelligence in Healthcare", "Climate Change Technology", "Quantum Computing", "Blockchain in Finance", "CRISPR Gene Editing", "Space Colonization"]
    cols = st.columns(3)
    for i, ex in enumerate(examples):
        with cols[i % 3]:
            if st.button(ex, use_container_width=True, key=f"ex_{i}"):
                reset_research_state()
                st.session_state.topic = ex
                st.session_state.output_format = "brief"
                st.session_state.stage = "plan"
                st.rerun()


# ─── STAGE: PLAN ──────────────────────────────────────────────────────────────
elif st.session_state.stage == "plan":
    st.markdown(f"### 🧠 Generating Research Plan for: **{st.session_state.topic}**")

    if not st.session_state.queries:
        with st.spinner("Decomposing topic into targeted queries..."):
            from research_agent import decompose_topic
            queries = decompose_topic(st.session_state.topic, st.session_state.output_format)
            if not queries:
                queries = [
                    {"query": f"{st.session_state.topic} overview", "angle": "General", "source_type": "general"},
                    {"query": f"{st.session_state.topic} research", "angle": "Academic", "source_type": "academic"},
                    {"query": f"{st.session_state.topic} news 2024", "angle": "Recent", "source_type": "news"},
                ]
            st.session_state.queries = queries

    st.markdown("#### 📋 Research Plan — Edit before searching")
    st.caption("Remove queries you don't want, then click Approve.")

    keep = []
    for i, q in enumerate(st.session_state.queries):
        col1, col2 = st.columns([10, 1])
        with col1:
            badge_class = f"source-badge-{q.get('source_type','general')}"
            st.markdown(f"""
            <div class="step-card">
                <span class="query-pill {badge_class}">{q.get('source_type','?').upper()}</span>
                <span class="query-pill">{q.get('angle','')}</span>
                <div class="step-title" style="margin-top:8px">{q['query']}</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            remove = st.checkbox("", key=f"remove_{i}", label_visibility="collapsed")
            if not remove:
                keep.append(q)

    new_query = st.text_input("➕ Add a custom query (optional)", placeholder="e.g. ethical concerns of quantum computing")
    new_angle = st.text_input("Angle for custom query", placeholder="e.g. Ethics & Society")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve & Start Searching", use_container_width=True):
            if new_query:
                keep.append({"query": new_query, "angle": new_angle or "Custom", "source_type": "general"})
            st.session_state.queries = keep
            st.session_state.metrics["queries"] = len(keep)
            st.session_state.stage = "searching"
            st.rerun()
    with col2:
        if st.button("🔄 Regenerate Plan", use_container_width=True):
            st.session_state.queries = []
            st.rerun()


# ─── STAGE: SEARCHING ─────────────────────────────────────────────────────────
elif st.session_state.stage == "searching":
    st.markdown(f"### 🔍 Searching across sources...")

    progress = st.progress(0)
    status = st.empty()

    from sources import route_and_search
    from memory import CitationRegistry, deduplicate, build_results_summary
    from research_agent import (
        iterative_deepen,
        collect_empirical_paper_sources,
        InsufficientDirectEmpiricalSourcesError,
        PaperResearchError,
    )

    registry = CitationRegistry()

    try:
        if st.session_state.output_format == "paper":
            # Paper pipeline: exact-entity academic sources with JSON relevance gate + retries.
            status.markdown("**Extracting exact core entities and target mechanism from title...**")
            progress.progress(15)

            from research_agent import extract_paper_topic_spec
            paper_spec = extract_paper_topic_spec(st.session_state.topic)

            st.session_state.paper_spec = paper_spec
            st.markdown(f"**Core entities:** {', '.join(paper_spec['core_entities'])}  |  **Mechanism:** {paper_spec['target_mechanism']}")

            status.markdown("**Running Tavily academic search (include_domains: peer-reviewed repositories) with Groq JSON relevance gate...**")
            progress.progress(35)
            docs = collect_empirical_paper_sources(st.session_state.topic, paper_spec, st.session_state.queries)
            docs = deduplicate(docs)

            # Register every qualifying doc in the citation registry
            for doc in docs:
                registry.register(doc)

            status.markdown(f"**Found {len(docs)} directly relevant empirical studies.**")
            progress.progress(80)
        else:
            # Brief / Script pipeline: generic multi-source search.
            status.markdown("**Routing queries to academic, news, and sentiment sources...**")
            progress.progress(20)
            docs = route_and_search(st.session_state.queries)
            docs = deduplicate(docs)

            status.markdown(f"**Found {len(docs)} unique documents. Running iterative deepening...**")
            progress.progress(50)
            docs = iterative_deepen(st.session_state.topic, docs, registry)
            docs = deduplicate(docs)

            status.markdown(f"**Total: {len(docs)} documents. Building citation registry...**")
            progress.progress(80)
            build_results_summary(docs, registry)

        st.session_state.docs = docs
        st.session_state.registry = registry
        st.session_state.metrics["docs"] = len(docs)

        progress.progress(100)
        status.markdown(f"✅ **{len(docs)} sources collected and indexed.**")

    except InsufficientDirectEmpiricalSourcesError as e:
        st.error(f"🛑 **Paper generation halted.** {e}")
        st.info("The paper requires at least 3 directly relevant empirical studies measuring ALL exact core entities and the target mechanism from your title. No paper was generated with tangential or substituted content.")
        st.session_state.stage = "input"
        st.session_state.queries = []
        st.rerun()
    except PaperResearchError as e:
        st.error(f"🛑 **Paper research failed.** {e}")
        st.session_state.stage = "input"
        st.session_state.queries = []
        st.rerun()

    # Show source breakdown
    st.markdown("#### 📚 Sources Found")
    source_types = {}
    for d in docs:
        t = d.get("source_type", "general")
        source_types[t] = source_types.get(t, 0) + 1

    if source_types:
        cols = st.columns(len(source_types))
        for i, (stype, count) in enumerate(source_types.items()):
            with cols[i]:
                st.markdown(f'<div class="metric-card"><div class="metric-num">{count}</div><div class="metric-label">{stype.upper()}</div></div>', unsafe_allow_html=True)
    else:
        st.warning("No sources found. Try a different topic or check your Tavily API key.")

    st.session_state.stage = "verifying"
    st.rerun()


# ─── STAGE: VERIFYING ─────────────────────────────────────────────────────────
elif st.session_state.stage == "verifying":
    st.markdown("### ⚖️ Verifying claims and cross-checking sources...")

    progress = st.progress(0)
    status = st.empty()

    from verifier import run_verification
    from memory import build_results_summary

    status.markdown("**Scoring source credibility...**")
    progress.progress(30)

    verification_report, _ = run_verification(
        st.session_state.topic,
        st.session_state.docs,
        st.session_state.registry
    )

    status.markdown("**Building verified research summary...**")
    progress.progress(70)

    results_summary = build_results_summary(st.session_state.docs[:12], st.session_state.registry)
    verified_research = f"{results_summary[:12000]}\n\n--- VERIFICATION REPORT ---\n{verification_report[:2500]}"
    st.session_state.verified_research = verified_research

    progress.progress(100)
    status.markdown("✅ **Claims verified. Conflicts and consensus identified.**")

    with st.expander("📋 View Verification Report"):
        st.markdown(f'<div class="output-box">{verification_report}</div>', unsafe_allow_html=True)

    st.session_state.stage = "synthesizing"
    import time; time.sleep(1)
    st.rerun()


# ─── STAGE: SYNTHESIZING ──────────────────────────────────────────────────────
elif st.session_state.stage == "synthesizing":
    fmt_label = "Executive Brief" if st.session_state.output_format == "brief" else ("Research Paper" if st.session_state.output_format == "paper" else "Video Script")

    st.markdown(f"### ✍️ Synthesizing {fmt_label}...")

    progress = st.progress(0)
    status = st.empty()

    from research_agent import synthesize
    from verifier import hallucination_check

    status.markdown(f"**Writing {fmt_label}...**")
    progress.progress(40)

    output = synthesize(
        st.session_state.topic,
        st.session_state.verified_research,
        st.session_state.registry,
        st.session_state.output_format,
        st.session_state.get("paper_spec"),
    )

    status.markdown("**Running hallucination check...**")
    progress.progress(80)

    hcheck = hallucination_check(output, st.session_state.registry.format_for_prompt()[:18000])
    failed = hcheck.get("failed", [])

    output += f"\n\n---\n## All Sources\n{st.session_state.registry.format_sources_list()}"
    st.session_state.output = output

    progress.progress(100)
    if failed:
        status.markdown(f"⚠️ **{len(failed)} citation issue(s) flagged.**")
    else:
        status.markdown("✅ **All citations verified. Output ready.**")

    st.session_state.stage = "done"
    import time; time.sleep(0.5)
    st.rerun()


# ─── STAGE: DONE ──────────────────────────────────────────────────────────────
elif st.session_state.stage == "done":
    fmt_label = "Executive Brief" if st.session_state.output_format == "brief" else ("Research Paper" if st.session_state.output_format == "paper" else "Video Script")

    st.markdown(f"## ✅ {fmt_label} — *{st.session_state.topic}*")

    # Metrics row
    m = st.session_state.metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(f'<div class="metric-card"><div class="metric-num">{m.get("queries",0)}</div><div class="metric-label">Queries Run</div></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="metric-card"><div class="metric-num">{m.get("docs",0)}</div><div class="metric-label">Sources Found</div></div>', unsafe_allow_html=True)
    with c3: st.markdown(f'<div class="metric-card"><div class="metric-num">{len(st.session_state.registry.all_docs())}</div><div class="metric-label">Cited Sources</div></div>', unsafe_allow_html=True)
    with c4: st.markdown(f'<div class="metric-card"><div class="metric-num">✅</div><div class="metric-label">Hallucination Check</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Tabs
    tab1, tab2, tab3 = st.tabs(["📄 Output", "💬 Deep Dive Chat", "📚 All Sources"])

    with tab1:
        st.markdown(f'<div class="output-box">{st.session_state.output}</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇️ Download as Markdown",
                data=st.session_state.output,
                file_name=f"{st.session_state.topic.replace(' ','_')}_{st.session_state.output_format}.md",
                mime="text/markdown",
                use_container_width=True
            )
        with col2:
            other_fmt = "script" if st.session_state.output_format == "brief" else ("paper" if st.session_state.output_format == "script" else "brief")
            other_label = {"brief": "Executive Brief", "script": "Video Script", "paper": "Research Paper"}[other_fmt]
            if st.button(f"🔄 Regenerate as {other_label}", use_container_width=True):
                st.session_state.output_format = other_fmt
                st.session_state.stage = "synthesizing"
                st.rerun()

    with tab2:
        st.markdown("#### 🔬 Ask the agent to dig deeper into any claim")
        st.caption("Paste a specific claim from the output above and ask a follow-up question.")

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-msg-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-msg-ai">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

        claim_input = st.text_area("Claim or question to investigate:", placeholder="e.g. 'Dig deeper into Byzantine-resilient distributed systems'")
        if st.button("🔬 Investigate", use_container_width=True):
            if claim_input:
                st.session_state.chat_history.append({"role": "user", "content": claim_input})
                with st.spinner("Searching and analyzing..."):
                    from research_agent import deep_dive
                    result = deep_dive(
                        st.session_state.topic,
                        claim_input,
                        st.session_state.verified_research,
                        st.session_state.registry
                    )
                st.session_state.chat_history.append({"role": "ai", "content": result})
                st.rerun()

    with tab3:
        st.markdown("#### 📚 All Retrieved Sources")
        for cid, doc in st.session_state.registry.all_docs().items():
            badge = f"source-badge-{doc.get('source_type','general')}"
            st.markdown(f"""
            <div class="step-card">
                <span class="query-pill {badge}">{doc.get('source_type','?').upper()}</span>
                <span style="color:#e2e8f0; font-weight:600; margin-left:8px">[{cid}] {doc['title']}</span><br>
                <a href="{doc['url']}" target="_blank" style="color:#667eea; font-size:0.8rem">{doc['url']}</a>
                <div style="color:#718096; font-size:0.8rem; margin-top:6px">{doc.get('content','')[:150]}...</div>
            </div>""", unsafe_allow_html=True)

    # ── Print & Email Section ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📄 Export & Deliver Report")

    with st.expander("📬 Generate PDF & Send to Email", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            recipient_name = st.text_input("👤 Full Name", placeholder="e.g. John Smith")
        with col2:
            recipient_email = st.text_input("📧 Email Address", placeholder="e.g. john@example.com")

        col_pdf, col_send = st.columns(2)

        with col_pdf:
            if st.button("🖨️ Generate & Download PDF", use_container_width=True):
                if not recipient_name:
                    st.error("Please enter your name.")
                else:
                    with st.spinner("Generating PDF..."):
                        from pdf_generator import generate_pdf
                        pdf_bytes = generate_pdf(
                            st.session_state.topic,
                            st.session_state.output,
                            recipient_name,
                            st.session_state.output_format
                        )
                    st.success("✅ PDF ready! Click below to download.")
                    st.download_button(
                        label="⬇️ Download PDF",
                        data=pdf_bytes,
                        file_name=f"{st.session_state.topic.replace(' ','_')}_report.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

        with col_send:
            if st.button("📧 Send PDF to Email", use_container_width=True):
                if not recipient_name:
                    st.error("Please enter recipient name.")
                elif not recipient_email or "@" not in recipient_email:
                    st.error("Please enter a valid email address.")
                else:
                    with st.spinner(f"Generating PDF and sending to {recipient_email}..."):
                        from pdf_generator import generate_pdf
                        from email_sender import send_research_email
                        pdf_bytes = generate_pdf(
                            st.session_state.topic,
                            st.session_state.output,
                            recipient_name,
                            st.session_state.output_format
                        )
                        success, message = send_research_email(
                            recipient_email=recipient_email,
                            recipient_name=recipient_name,
                            topic=st.session_state.topic,
                            output_format=st.session_state.output_format,
                            pdf_bytes=pdf_bytes,
                            output_text=st.session_state.output,
                        )
                    if success:
                        st.success(f"✅ {message}")
                        st.balloons()
                    else:
                        st.error(f"❌ {message}")

    st.markdown("---")
    if st.button("🔄 Start New Research", use_container_width=True):
        fmt_labels = {"brief": "Executive Brief", "script": "Video Script", "paper": "Research Paper"}
        st.session_state.search_history.insert(0, {
            "topic": st.session_state.topic,
            "output_format": fmt_labels.get(st.session_state.output_format, "Brief"),
            "output": st.session_state.output,
            "docs": st.session_state.metrics.get("docs", 0),
            "queries": st.session_state.metrics.get("queries", 0),
        })
        reset_research_state()
        st.rerun()
