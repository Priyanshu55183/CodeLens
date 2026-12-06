# CodeLens 🔍

**Accuracy-First Codebase Q&A Agent**

> An AI assistant that lets you talk to any GitHub codebase with zero hallucinations and exact file:line citations.

---

## 💡 What is CodeLens?

**CodeLens** is a developer tool that answers questions about large, unfamiliar codebases. 

Unlike generic AI chat tools that guess or make up answers when they don't know the code, CodeLens is built with an **accuracy-first philosophy**:
- It reads the real source code from your repository.
- It finds the exact relevant functions, classes, and logic.
- It quotes line-by-line evidence (`[file_path:start_line-end_line]`) for every claim it makes.
- If the code doesn't contain the answer, it tells you honestly instead of hallucinating.

---

## 🛠️ Tech Stack

### 🧠 Retrieval & AI Pipeline
| Component | Technology | Role in CodeLens |
|:---|:---|:---|
| **Code Parsing** | `Tree-sitter` | AST-aware parsing that splits code at function & class boundaries |
| **Vector Search** | `ChromaDB` + `OpenAI` | 1536-dimensional dense embeddings (`text-embedding-3-small`) |
| **Keyword Search** | `BM25 (rank-bm25)` | Sparse keyword matching tailored for code tokens (`camelCase`, `snake_case`) |
| **Hybrid Fusion** | `Reciprocal Rank Fusion` | Merges dense vector + sparse BM25 scores (`k=60`) |
| **Re-Ranking** | `Cross-Encoder (MiniLM)` | Joint deep re-scoring of top 20 candidates down to top 5 |
| **LLM Engine** | `OpenAI` • `Claude` • `Gemini` | Multi-provider grounded answers with real-time token streaming |

### ⚡ Infrastructure & Developer Experience
| Component | Technology | Role in CodeLens |
|:---|:---|:---|
| **Core & Validation** | `Python 3.11+` • `Pydantic v2` | Strongly typed architecture and strict data contracts |
| **REST API** | `FastAPI` • `Uvicorn` | High-performance server with Server-Sent Events (SSE) streaming |
| **Terminal CLI** | `Rich` | Interactive console with live token streaming and syntax highlighting |
| **Quality & Tests** | `Pytest` • `LLM-as-a-Judge` | 208 automated unit/integration tests + faithfulness benchmarks |


---

## ⚙️ How It Works (In 4 Simple Steps)

```
1. INDEX
   GitHub Repo ──► Tree-sitter (AST) ──► Chunks (Functions & Classes) ──► ChromaDB + BM25

2. SEARCH
   Your Question ──► Hybrid Search (Dense Vector + Sparse BM25) ──► Top Candidates

3. RE-RANK
   Top Candidates ──► Cross-Encoder ──► Top 5 Most Relevant Snippets

4. ANSWER
   Snippets + Grounding Prompt ──► LLM ──► Word-by-Word Answer with [file:line] Citations
```

---

## 🚀 Quick Start (3 Steps)

### 1. Install

```bash
git clone https://github.com/Priyanshu55183/CodeLens.git
cd CodeLens

python -m venv venv
venv\Scripts\activate   # On Mac/Linux: source venv/bin/activate

pip install -e .
```

### 2. Configure Your API Key

Create a `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Open `.env` and add your settings:
```env
OPENAI_API_KEY=sk-your-openai-key-here
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini

# Optional: If you don't have OpenAI credits, use 100% FREE local embeddings:
# EMBEDDING_MODEL=all-MiniLM-L6-v2
```
*(You can also use `anthropic` or `gemini` by setting `LLM_PROVIDER` and adding their respective API keys. If using `all-MiniLM-L6-v2`, no OpenAI key is needed at all!)*


### 3. Index & Ask!

```bash
# Index any public GitHub repo
codelens index https://github.com/pallets/click

# Ask a question (streams answer in real-time)
codelens ask https://github.com/pallets/click "How does Click parse command-line arguments?"
```

---

## 💻 CLI Commands

### `codelens index <repo_url>`
Clones the repo, parses every source file with Tree-sitter, and creates the vector & keyword indices.
```bash
codelens index https://github.com/pallets/click
```

### `codelens ask <repo_url> "<question>"`
Answers questions using hybrid search and streams the answer word-by-word.
```bash
codelens ask https://github.com/pallets/click "How do decorators work in Click?"
```
*Options:*
- `--no-stream`: Disables real-time streaming and waits for the full response.
- `--mode [hybrid|vector|bm25]`: Chooses retrieval method (default: `hybrid`).
- `--no-rerank`: Skips cross-encoder re-ranking.

### `codelens find <repo_url> <symbol_name>`
Instantly finds where a function, class, or method is defined without calling an LLM:
```bash
codelens find https://github.com/pallets/click OptionParser
```
*Options:*
- `--type [function|class|method]`: Filter by symbol type.
- `--exact`: Require an exact name match instead of fuzzy search.

### `codelens serve`
Starts the local FastAPI REST API server:
```bash
codelens serve
```
Interactive API docs will be ready at: **http://127.0.0.1:8000/docs**

---

## 🌐 REST API Endpoints

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | Check service health and configured LLM |
| `GET` | `/repos/status?repo_url=...` | Check if a repository is already indexed |
| `POST` | `/repos/index` | Index a repository via API |
| `POST` | `/repos/ask` | Ask a question (returns full JSON response) |
| `POST` | `/repos/ask/stream` | Ask a question with Server-Sent Events (SSE) streaming |
| `POST` | `/repos/find` | Look up symbol definitions |

---

## 🧪 Testing

Run the full automated test suite anytime:

```bash
pytest
```

Output:
```text
208 passed in 13s (100% pass rate)
```

---

## 📄 License

MIT License. Free for personal and commercial use.
