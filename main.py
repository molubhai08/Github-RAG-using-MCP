"""
main.py
-------
FastAPI application — serves the chat UI and exposes:

  GET  /              → chat UI (static/index.html)
  GET  /health        → index status
  GET  /ask?q=...     → SSE streaming RAG answer
  POST /api/index     → trigger indexer in background
  GET  /api/files     → list repo files  (via MCP)
  GET  /api/commits   → commit history   (via MCP)
  GET  /api/file      → raw file content (via MCP)
  GET  /api/info      → repo metadata    (via MCP)

Run:  uvicorn main:app --reload --port 8000
"""

import os
import json
import asyncio
import subprocess
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, BackgroundTasks
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from rag_agent import RAGAgent, call_mcp_tool

load_dotenv()

GITHUB_REPO = os.getenv("GITHUB_REPO", "molubhai08/Flipkart-Gridlock")
META_FILE   = "./index_meta.json"

agent: RAGAgent | None = None


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    agent = RAGAgent()
    yield


# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(title="Git RAG API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    indexed = os.path.exists("./chroma_db") and os.path.exists(META_FILE)
    meta = {}
    if indexed:
        with open(META_FILE) as f:
            meta = json.load(f)
    return {"status": "ok", "indexed": indexed, "repo": GITHUB_REPO, **meta}


@app.get("/ask")
async def ask(q: str = Query(..., description="Question about the repository")):
    """SSE endpoint — streams RAG answer token by token."""

    async def generate():
        yield f"data: {json.dumps({'type': 'start'})}\n\n"
        try:
            async for token in agent.ask_stream(q):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Indexing ──────────────────────────────────────────────────────────────────

_indexing_status = {"running": False, "message": "idle"}


def _run_indexer():
    global _indexing_status
    _indexing_status = {"running": True, "message": "Indexing in progress…"}
    try:
        result = subprocess.run(
            ["python", "indexer.py"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            agent.reload_db()
            _indexing_status = {"running": False, "message": "Indexing complete ✅"}
        else:
            _indexing_status = {"running": False, "message": f"Error: {result.stderr[-300:]}"}
    except Exception as e:
        _indexing_status = {"running": False, "message": f"Failed: {e}"}


@app.post("/api/index")
async def trigger_index(background_tasks: BackgroundTasks):
    if _indexing_status["running"]:
        return {"status": "already_running"}
    background_tasks.add_task(_run_indexer)
    return {"status": "started", "repo": GITHUB_REPO}


@app.get("/api/index/status")
async def index_status():
    return _indexing_status


# ── MCP proxy endpoints (for UI sidebar) ─────────────────────────────────────

@app.get("/api/files")
async def api_list_files(extension: str = ""):
    return await call_mcp_tool("list_files", {"extension": extension})


@app.get("/api/commits")
async def api_commits(filepath: str = "", limit: int = 10):
    return await call_mcp_tool("get_commit_history", {"filepath": filepath, "limit": limit})


@app.get("/api/file")
async def api_file_content(path: str):
    return await call_mcp_tool("get_file_content", {"filepath": path})


@app.get("/api/info")
async def api_repo_info():
    return await call_mcp_tool("get_repo_info", {})
