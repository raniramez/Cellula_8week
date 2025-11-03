# Chat with Your Context — FastAPI + llama3 (Ollama) + Tavily

A context-aware conversational agent:
- Context Presence Judge
- Web Search (Tavily)
- Context Relevance Checker
- Context Splitter
- Final answer using a local **llama3** model via **Ollama**

Two execution modes:
- **pipeline** (default): deterministic flow 
- **react**: LangChain ReAct agent using `initialize_agent` 

---

## Project Layout

```
langchain_chat_with_context/
├── agent/
│   └── agent_runner.py
├── prompts/
│   ├── context_judge_prompt.txt
│   ├── relevance_checker_prompt.txt
│   └── context_splitter_prompt.txt
├── tools/
│   ├── context_presence_judge.py
│   ├── web_search_tool.py
│   ├── context_relevance_checker.py
│   └── context_splitter.py
├── tests/
│   └── basic_smoke_test.py
├── ui/
│   └── index.html
├── main.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Prerequisites (Windows-friendly)

1) **Python 3.10–3.11**
2) **Ollama** installed and running: https://ollama.com/download
3) Pull **llama3** locally:
   ```bash
   ollama pull llama3
   ollama serve
   ```
4) A **Tavily API key**.

---

## Setup in VS Code (fresh venv)

```bash
# From the project folder
py -3.11 -m venv .venv
.venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

# Set your env (PowerShell example)
cp .env.example .env
notepad .env   # paste your TAVILY_API_KEY
# Or: setx TAVILY_API_KEY "YOUR_KEY"

# Run the API
uvicorn main:app --reload
```

Visit: http://127.0.0.1:8000/docs and http://127.0.0.1:8000/ui/index.html (if you serve static files).

---

## Using the Endpoint

Example request (VS Code REST Client / Thunder Client / curl):

```http
POST http://127.0.0.1:8000/chat
Content-Type: application/json

{
  "message": "Tell me how attention mechanisms are used in transformers.",
  "mode": "pipeline",
  "return_logs": true
}
```

Response contains the final `answer` and optional `logs` of intermediate tool outputs.

---


## Common gotchas

- If you see `Tavily API key missing`, create a `.env` file with:
  ```env
  TAVILY_API_KEY=YOUR_KEY_HERE
  ```
- If `Ollama` isn't found, install it and pull `llama3` as shown above.
- If ports are busy, run `uvicorn main:app --port 8010 --reload`

---

## Tests

Run a couple of sanity checks:

```bash
pytest -q
```

---

## License

MIT – for your internship submission and future tinkering.
