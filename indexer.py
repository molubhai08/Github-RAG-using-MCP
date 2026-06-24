"""
indexer.py
----------
One-shot script that pulls every code file from the GitHub repo via
the MCP server's REST tools, chunks them, embeds with all-MiniLM-L6-v2,
and persists to ChromaDB.

Prerequisites:  python git_mcp_server.py   (must be running on port 8001)
Run:            python indexer.py
"""

import os
import json
import base64
import asyncio
import httpx
from tqdm import tqdm
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

GITHUB_REPO  = os.getenv("GITHUB_REPO", "molubhai08/Flipkart-Gridlock")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
CHROMA_DIR   = "./chroma_db"
META_FILE    = "./index_meta.json"

# File types worth indexing
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".go", ".rs", ".cpp", ".c", ".h",
    ".md", ".txt", ".json", ".yaml", ".yml",
    ".html", ".css", ".sh", ".env.example",
}

GH_BASE = f"https://api.github.com/repos/{GITHUB_REPO}"


def _headers() -> dict:
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if GITHUB_TOKEN:
        h["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return h


# ── GitHub API fetchers (sync wrappers for simplicity in a one-shot script) ───

def fetch_file_tree() -> list[str]:
    with httpx.Client(timeout=30) as client:
        r = client.get(f"{GH_BASE}/git/trees/HEAD?recursive=1", headers=_headers())
        r.raise_for_status()
        tree = r.json().get("tree", [])
    return [item["path"] for item in tree if item["type"] == "blob"]


def fetch_file_content(filepath: str) -> str:
    with httpx.Client(timeout=20) as client:
        r = client.get(f"{GH_BASE}/contents/{filepath}", headers=_headers())
        data = r.json()
    if isinstance(data, dict) and "content" in data:
        return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
    return ""


# ── Main indexing logic ───────────────────────────────────────────────────────

def index_repo():
    print(f"\n📡 Connecting to GitHub: {GITHUB_REPO}")
    all_files = fetch_file_tree()

    code_files = [
        f for f in all_files
        if any(f.endswith(ext) for ext in CODE_EXTENSIONS)
    ]
    print(f"📁 {len(all_files)} total files  →  {len(code_files)} indexable files")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=60,
        separators=["\n\n", "\n", " ", ""],
    )

    print("🤖 Loading embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    docs = []
    skipped = 0

    for filepath in tqdm(code_files, desc="Fetching & chunking", unit="file"):
        try:
            content = fetch_file_content(filepath)
            if not content.strip():
                skipped += 1
                continue
            chunks = splitter.create_documents(
                [content],
                metadatas=[{
                    "source": filepath,
                    "repo": GITHUB_REPO,
                    "language": filepath.rsplit(".", 1)[-1] if "." in filepath else "unknown",
                }],
            )
            docs.extend(chunks)
        except Exception as e:
            tqdm.write(f"  ⚠ Skipping {filepath}: {e}")
            skipped += 1

    print(f"\n🧠 Embedding {len(docs)} chunks into ChromaDB  (skipped {skipped} files)...")

    # Clear existing index if it exists
    if os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)

    db = Chroma.from_documents(docs, embeddings, persist_directory=CHROMA_DIR)

    meta = {
        "repo": GITHUB_REPO,
        "total_files": len(all_files),
        "indexed_files": len(code_files) - skipped,
        "chunks": len(docs),
    }
    with open(META_FILE, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅ Done!  {len(docs)} chunks from {len(code_files) - skipped} files persisted to {CHROMA_DIR}")
    return meta


if __name__ == "__main__":
    index_repo()
