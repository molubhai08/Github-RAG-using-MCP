# Git RAG + MCP — Flipkart-Gridlock

Chat with any GitHub repository using **RAG + MCP + Groq**.  
No cloning. The MCP server reads the repo live via GitHub API.

## Architecture

```
Browser (Chat UI)
      │  SSE streaming
      ▼
FastAPI  (port 8000)
  ├─ /ask          → RAG pipeline → Groq streaming
  ├─ /api/files    ─┐
  ├─ /api/commits   ├─ proxy → MCP server (port 8001)
  └─ /api/info     ─┘

MCP Server  (port 8001)
  ├─ list_files         ─┐
  ├─ get_file_content    │
  ├─ get_commit_history  ├─ GitHub REST API (no clone)
  ├─ get_diff            │
  └─ get_repo_info      ─┘

ChromaDB  (./chroma_db)
  └─ HuggingFace all-MiniLM-L6-v2 embeddings
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure `.env`
```env
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.1-8b-instant
GITHUB_REPO=molubhai08/Flipkart-Gridlock
MCP_PORT=8001
APP_PORT=8000

# Optional — only needed for private repos
# GITHUB_TOKEN=ghp_...
```

### 3. Start the MCP server (Terminal 1)
```bash
python git_mcp_server.py
```
MCP endpoint: `http://localhost:8001/mcp`

### 4. Index the repository (Terminal 2 — run once)
```bash
python indexer.py
```
This fetches all code files via GitHub API and embeds them into ChromaDB.

### 5. Start the FastAPI app (Terminal 2)
```bash
uvicorn main:app --reload --port 8000
```

### 6. Open the UI
```
http://localhost:8000
```

Click **"Index Repository"** in the sidebar if you haven't run `indexer.py` yet.

## File Structure

```
mcp - RAG/
├── .env                  ← API keys & config
├── requirements.txt      ← Python deps
├── git_mcp_server.py     ← FastMCP server (GitHub API tools)
├── indexer.py            ← One-shot repo indexer → ChromaDB
├── rag_agent.py          ← RAG logic (ChromaDB + MCP + Groq)
├── main.py               ← FastAPI app + SSE streaming
├── static/
│   └── index.html        ← Chat UI (dark glassmorphism)
└── chroma_db/            ← Auto-created after indexing
```

## MCP Tools

| Tool | Description |
|------|-------------|
| `list_files` | List all repo files (optional extension filter) |
| `get_file_content` | Fetch raw file content from GitHub |
| `get_commit_history` | Recent commits (repo or file-specific) |
| `get_diff` | Unified diff for a commit SHA |
| `get_repo_info` | Stars, forks, language, description |
| `search_code` | Search code patterns across the repo |
