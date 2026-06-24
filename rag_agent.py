"""
rag_agent.py
------------
Core RAG logic:
  1. Similarity search in ChromaDB (embedded chunks of the repo)
  2. Live file content via MCP tool call  (proper MCP protocol)
  3. Streaming answer from Groq (llama-3.1-8b-instant)

Exposes:  RAGAgent.ask_stream(question) → AsyncGenerator[str, None]
"""

import os
import json
from typing import AsyncGenerator
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from groq import AsyncGroq
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

load_dotenv()

CHROMA_DIR  = "./chroma_db"
GROQ_MODEL  = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
MCP_PORT    = os.getenv("MCP_PORT", "8001")
MCP_URL     = f"http://localhost:{MCP_PORT}/mcp"
GITHUB_REPO = os.getenv("GITHUB_REPO", "molubhai08/Flipkart-Gridlock")

SYSTEM_PROMPT = f"""You are an expert code assistant for the GitHub repository **{GITHUB_REPO}**.
You have access to the repository's source code, documentation, and commit history through RAG retrieval and live MCP tool results.

Guidelines:
- Answer precisely using only the provided context.
- Always wrap code in markdown fenced code blocks with the correct language tag.
- Reference file paths when relevant (e.g., `src/utils.py`).
- If the context doesn't contain the answer, say so clearly — don't hallucinate.
- Be concise but complete."""


# ── MCP tool caller ────────────────────────────────────────────────────────────

async def call_mcp_tool(tool: str, args: dict) -> str:
    """Call a tool on the running MCP server using the MCP protocol."""
    try:
        async with streamablehttp_client(MCP_URL) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool, args)
                if result.content:
                    return result.content[0].text
                return ""
    except Exception as e:
        return f"[MCP error: {e}]"


# ── RAG Agent ──────────────────────────────────────────────────────────────────

class RAGAgent:
    def __init__(self):
        self.groq = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        self.db: Chroma | None = None
        self._load_db()

    def _load_db(self):
        if os.path.exists(CHROMA_DIR):
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            self.db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
            print(f"✅ ChromaDB loaded from {CHROMA_DIR}")
        else:
            print("⚠  ChromaDB not found — run indexer.py first")

    def reload_db(self):
        """Reload ChromaDB after re-indexing."""
        self._load_db()

    def _retrieve(self, question: str, k: int = 5) -> tuple[str, list[str]]:
        """Return (context_block, list_of_source_files)."""
        if not self.db:
            return "", []
        chunks = self.db.similarity_search(question, k=k)
        sources = list(dict.fromkeys(c.metadata["source"] for c in chunks))  # preserve order
        context = "\n\n".join(
            f"### `{c.metadata['source']}`\n```{c.metadata.get('language','')}\n{c.page_content}\n```"
            for c in chunks
        )
        return context, sources

    async def ask_stream(self, question: str) -> AsyncGenerator[str, None]:
        """
        Full RAG pipeline:
          retrieve → fetch live file via MCP → stream Groq answer
        """
        # 1. Vector retrieval
        context, sources = self._retrieve(question)

        # 2. Live file content via MCP (top source file)
        live_block = ""
        if sources:
            raw = await call_mcp_tool("get_file_content", {"filepath": sources[0]})
            if raw and not raw.startswith("[MCP error"):
                preview = raw[:2500]
                lang = sources[0].rsplit(".", 1)[-1] if "." in sources[0] else ""
                live_block = (
                    f"\n\n---\n**Live file from MCP — `{sources[0]}`:**\n"
                    f"```{lang}\n{preview}\n```"
                )

        # 3. Build prompt
        user_content = (
            f"**Retrieved context from ChromaDB:**\n\n{context or '_(no indexed context found)_'}"
            f"{live_block}"
            f"\n\n---\n**Question:** {question}"
        )

        # 4. Stream from Groq
        stream = await self.groq.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            stream=True,
            max_tokens=1024,
            temperature=0.3,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async def ask(self, question: str) -> str:
        """Non-streaming version for CLI use."""
        return "".join([token async for token in self.ask_stream(question)])
