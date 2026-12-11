# 🔬 Research AI Agent

A powerful AI agent that takes any broad topic, searches academic papers, news, and forums, cross-verifies conflicting claims, and compiles a cited executive brief or video script.

## Features

- 🧠 Sub-query decomposition into 7-10 targeted searches
- 🔍 Multi-source discovery — arXiv, Semantic Scholar, News, Reddit, Hacker News
- ⚖️ Claim extraction, credibility scoring & conflict detection
- ✍️ Executive brief or video script generation
- 🛡️ Hallucination check on all citations
- 📄 PDF export with recipient name
- 📧 Email delivery via Gmail
- 💬 Interactive deep-dive chat on any claim

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/research-ai-agent.git
cd research-ai-agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your API keys
```bash
cp .env.example .env
```
Edit `.env` and fill in your keys:
- **Groq** — free at console.groq.com
- **Tavily** — free at app.tavily.com
- **Gmail App Password** — myaccount.google.com → Security → App Passwords

### 4. Run
```bash
py -m streamlit run app.py
```

## Deploy to Streamlit Cloud

1. Push to GitHub
2. Go to share.streamlit.io
3. Connect your repo
4. Add secrets in the Streamlit dashboard
5. Deploy

## Tech Stack

- LangChain + Groq (LLaMA / Qwen)
- Tavily Search API
- arXiv + Semantic Scholar APIs
- Streamlit
- ReportLab (PDF)
- Gmail SMTP
