\
import os
import requests
from langchain.tools import Tool

TAVILY_ENDPOINT = "https://api.tavily.com/search"

def _tavily_search(query: str, api_key: str, max_results: int = 5) -> str:
    """
    Minimal Tavily search wrapper using raw HTTP.
    Returns a compact text summary joined from top results.
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "query": query,
        "max_results": max_results,
        "include_answer": True,
        "search_depth": "basic"
    }
    resp = requests.post(TAVILY_ENDPOINT, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    # Prefer the single synthesized 'answer' if present; otherwise join snippets
    if isinstance(data, dict) and data.get("answer"):
        return data["answer"]
    results = data.get("results", [])
    chunks = []
    for r in results[:max_results]:
        # Prefer 'content' or 'snippet'
        chunks.append(r.get("content") or r.get("snippet") or "")
    text = "\n".join([c for c in chunks if c]).strip()
    return text or "No results."

def build_web_search_tool():
    """
    Builds a LangChain Tool that searches Tavily.
    Requires env var TAVILY_API_KEY to be set.
    """
    api_key = os.getenv("TAVILY_API_KEY", "").strip()

    if not api_key:
        # Build a tool that politely explains what's missing (keeps the agent from crashing).
        def _missing(_query: str) -> str:
            return "Tavily API key missing. Set TAVILY_API_KEY in your environment."
        return Tool.from_function(
            func=_missing,
            name="WebSearchTool",
            description="Searches the web to retrieve missing context (Tavily)."
        )

    def _search(query: str) -> str:
        return _tavily_search(query, api_key=api_key)

    return Tool.from_function(
        func=_search,
        name="WebSearchTool",
        description="Searches the web to retrieve missing context (Tavily)."
    )
