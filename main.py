\
import os
from typing import Optional, Any, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

from agent.agent_runner import build_llm, run_react_agent, run_pipeline

app = FastAPI(title="Chat with Your Context (FastAPI + llama3)",
              description="A context-aware agent that uses Tavily for web search and follows the PDF flow.")

class ChatRequest(BaseModel):
    message: str
    mode: Optional[str] = "pipeline"  # "pipeline" | "react"
    return_logs: Optional[bool] = True

class ChatResponse(BaseModel):
    answer: str
    logs: Optional[Any] = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        llm = build_llm()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM init failed: {e}")

    if req.mode == "react":
        out = run_react_agent(req.message, llm=llm)
        return {"answer": out.get("answer", ""), "logs": None if not req.return_logs else []}
    else:
        out = run_pipeline(req.message, llm=llm)
        return {"answer": out.get("answer", ""), "logs": None if not req.return_logs else out.get("logs", [])}
