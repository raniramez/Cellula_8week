\
import json
import os
from typing import List, Dict, Any, Optional

from langchain.agents import AgentType, initialize_agent
from langchain_community.llms import Ollama

from tools.context_presence_judge import build_context_presence_tool
from tools.web_search_tool import build_web_search_tool
from tools.context_relevance_checker import build_relevance_tool
from tools.context_splitter import build_context_splitter_tool

def build_llm():
    """
    Creates a local llama3 LLM via Ollama. Make sure you have Ollama installed and:
        ollama pull llama3
    """
    model_name = os.getenv("OLLAMA_MODEL", "llama3")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")  # default
    return Ollama(model=model_name, base_url=base_url)

def build_tools(llm):
    return [
        build_context_presence_tool(llm),
        build_web_search_tool(),
        build_relevance_tool(llm),
        build_context_splitter_tool(llm),
    ]

def run_react_agent(message: str, llm=None) -> Dict[str, Any]:
    """
    ReAct-style agent using LangChain's initialize_agent for parity with the PDF.
    """
    if llm is None:
        llm = build_llm()
    tools = build_tools(llm)

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.REACT_DESCRIPTION,
        verbose=True,  # keeps logs in console
        handle_parsing_errors=True
    )
    response = agent.run(message)
    return {"answer": response}

def run_pipeline(message: str, llm=None) -> Dict[str, Any]:
    """
    A deterministic pipeline that mirrors the PDF tool flow.
    This avoids version skews while preserving the same logic.
    """
    if llm is None:
        llm = build_llm()

    # Build tools
    t_presence = build_context_presence_tool(llm)
    t_search   = build_web_search_tool()
    t_rel      = build_relevance_tool(llm)
    t_split    = build_context_splitter_tool(llm)

    logs: List[Dict[str, str]] = []

    verdict = t_presence.run(message).strip()
    logs.append({"tool": "ContextPresenceJudge", "output": verdict})

    background = ""
    question = message

    if verdict == "context_missing":
        # Fetch background using web search
        web_bg = t_search.run(message)
        logs.append({"tool": "WebSearchTool", "output": web_bg[:500]})
        background = web_bg
    else:
        # Split and then check relevance
        split_raw = t_split.run(message)
        logs.append({"tool": "ContextSplitter", "output": split_raw[:500]})
        try:
            data = json.loads(split_raw)
            background = data.get("background", "")
            question   = data.get("question", message)
        except Exception:
            background = message
            question   = message

        rel_raw = t_rel.run(json.dumps({"question": question, "context": background}))
        logs.append({"tool": "ContextRelevanceChecker", "output": rel_raw})
        if rel_raw.lower().startswith("irrelevant"):
            background = ""  # drop noisy context

    # Final answer prompt (kept inline for simplicity)
    final_prompt = (
        "You answer clearly and concisely.\n"
        f"Background (may be empty): {background}\n"
        f"Question: {question}\n"
        "Answer:"
    )
    answer = llm(final_prompt)
    return {"answer": answer, "logs": logs}
