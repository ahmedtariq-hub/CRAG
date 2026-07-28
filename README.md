# Corrective RAG (CRAG)

An implementation of Corrective Retrieval-Augmented Generation — a RAG pipeline that evaluates the relevance of retrieved documents before generating an answer, and falls back to web search when local knowledge is insufficient.

## How it works

1. **Retrieve** — similarity search over PDF-derived chunks (Chroma + HuggingFace embeddings)
2. **Evaluate** — an LLM scores each retrieved chunk for relevance to the question
   - **CORRECT** — at least one chunk is highly relevant → use retrieved docs
   - **INCORRECT** — no chunk is relevant → discard local docs, use web search
   - **AMBIGUOUS** — mixed relevance → combine retrieved + web results
3. **Web search** (if needed) — fallback via DuckDuckGo when local documents are insufficient
4. **Refine** — decompose context into sentences, filter out irrelevant ones with an LLM, recompose into a clean context
5. **Generate** — answer strictly from the refined context

## Tech stack

- **Orchestration:** LangGraph (state machine)
- **LLM:** Groq (`llama-3.3-70b-versatile`)
- **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
- **Vector store:** Chroma
- **Web search:** DuckDuckGo Search API
- **Framework:** LangChain

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with:
```
GROQ_API_KEY=your_key_here
```

Open `crag.ipynb` and run cells top to bottom. Place your source PDFs in the project root before running.

## Notes

This project was built as a hands-on implementation of the CRAG architecture, adapting a reference pipeline to a Groq + HuggingFace + Chroma stack instead of OpenAI + FAISS.
