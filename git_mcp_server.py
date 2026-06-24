"""
git_mcp_server.py
-----------------
FastMCP server that exposes GitHub repository tools over MCP protocol.
Uses the GitHub REST API — no cloning required.

Run:  python git_mcp_server.py
MCP endpoint:  http://localhost:8001/mcp
"""

import os
import base64
import asyncio
import httpx
import uvicorn
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

GITHUB_REPO = os.getenv("GITHUB_REPO", "molubhai08/Flipkart-Gridlock")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
MCP_PORT = int(os.getenv("MCP_PORT", "8001"))
GH_BASE = f"https://api.github.com/repos/{GITHUB_REPO}"

# ── GitHub API helpers ────────────────────────────────────────────────────────

def _headers(accept: str = "application/vnd.github+json") -> dict:
    h = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
    if GITHUB_TOKEN:
        h["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return h


async def _gh_json(path: str) -> dict | list:
    url = f"{GH_BASE}/{path}" if not path.startswith("http") else path
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, headers=_headers())
        r.raise_for_status()
        return r.json()


async def _gh_text(url: str) -> str:
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, headers=_headers("application/vnd.github.diff"))
        return r.text


# ── FastMCP tool definitions ──────────────────────────────────────────────────

mcp = FastMCP("git-rag-server")


@mcp.tool()
async def list_files(extension: str = "") -> list[str]:
    """List all files tracked in the GitHub repo, optionally filtered by extension."""
    data = await _gh_json("git/trees/HEAD?recursive=1")
    files = [item["path"] for item in data.get("tree", []) if item["type"] == "blob"]
    if extension:
        ext = extension if extension.startswith(".") else f".{extension}"
        files = [f for f in files if f.endswith(ext)]
    return files


@mcp.tool()
async def get_file_content(filepath: str) -> str:
    """Get the raw content of a file from the GitHub repo."""
    data = await _gh_json(f"contents/{filepath}")
    if isinstance(data, dict) and "content" in data:
        return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
    msg = data.get("message", "Unknown error") if isinstance(data, dict) else "Not found"
    return f"[Error] {msg}"


@mcp.tool()
async def get_commit_history(filepath: str = "", limit: int = 10) -> list[dict]:
    """Get recent commit history for the repo or a specific file."""
    path = f"commits?per_page={limit}"
    if filepath:
        path += f"&path={filepath}"
    commits = await _gh_json(path)
    if not isinstance(commits, list):
        return []
    return [
        {
            "sha": c["sha"][:7],
            "full_sha": c["sha"],
            "message": c["commit"]["message"].strip().splitlines()[0],
            "author": c["commit"]["author"]["name"],
            "date": c["commit"]["author"]["date"],
            "url": c["html_url"],
        }
        for c in commits
    ]


@mcp.tool()
async def get_diff(commit_sha: str) -> str:
    """Get the unified diff introduced by a specific commit (truncated to 4000 chars)."""
    url = f"{GH_BASE}/commits/{commit_sha}"
    diff = await _gh_text(url)
    return diff[:4000]


@mcp.tool()
async def get_repo_info() -> dict:
    """Get metadata about the repository (stars, description, language, etc.)."""
    data = await _gh_json("")
    if not isinstance(data, dict):
        return {}
    return {
        "name": data.get("full_name"),
        "description": data.get("description"),
        "language": data.get("language"),
        "stars": data.get("stargazers_count"),
        "forks": data.get("forks_count"),
        "open_issues": data.get("open_issues_count"),
        "default_branch": data.get("default_branch"),
        "url": data.get("html_url"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
    }


@mcp.tool()
async def search_code(query: str) -> list[dict]:
    """Search for code patterns across the repository."""
    url = f"https://api.github.com/search/code?q={query}+repo:{GITHUB_REPO}"
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, headers=_headers())
        data = r.json()
    items = data.get("items", [])
    return [{"path": i["path"], "url": i["html_url"]} for i in items[:10]]


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"🚀 Starting Git MCP Server on port {MCP_PORT}")
    print(f"📦 Repository: {GITHUB_REPO}")
    print(f"🔌 MCP endpoint: http://localhost:{MCP_PORT}/mcp")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=MCP_PORT)
