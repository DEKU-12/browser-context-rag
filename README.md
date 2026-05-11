# 🧠 Browser Context RAG

> Built as a proof-of-concept for [Dex](https://joindex.com) — showing how to solve their core context relevance problem.

## The Problem

Dex stores hundreds of browsing memories about a user. When the user asks a question, which memories are actually relevant *right now*? Injecting everything into the LLM is expensive and noisy. Picking the wrong ones gives a useless answer.

## The Solution

A RAG pipeline that:
1. Takes the user's **current page context** (URL, title, content)
2. **Semantically retrieves** the top-3 most relevant memories from ChromaDB
3. **Injects only those memories** into the LLM prompt
4. Returns a **personalised, context-aware response**

Same architecture as [NL2SQL](https://huggingface.co/spaces/DEKU02/nl2sql) — achieving 96.6% accuracy by injecting only relevant context at query time.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run demo.py
```

1. Enter your [Groq API key](https://console.groq.com) in the sidebar
2. Click **Seed Memory Store**
3. Pick a scenario or enter your own page context
4. Hit **Run Context RAG**

## Project Structure

```
browser-context-rag/
├── memory_store.py      # ChromaDB setup + semantic memory retrieval
├── context_composer.py  # Context injection + LLM response generation
├── demo.py              # Streamlit UI with before/after comparison
└── requirements.txt
```

## Stack

- **ChromaDB** — vector database for browsing memories
- **Sentence Transformers** — semantic embeddings
- **Groq (LLaMA 3.3 70B)** — LLM inference
- **Streamlit** — demo UI

## Built By

**Ayush Meshram** — M.S. Data Science, GWU (May 2026)  
[GitHub](https://github.com/DEKU-12) · [NL2SQL Demo](https://huggingface.co/spaces/DEKU02/nl2sql) · ayush120320@gmail.com
