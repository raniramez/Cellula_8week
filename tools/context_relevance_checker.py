\
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.tools import Tool

def build_relevance_tool(llm):
    """
    Checks if supplied context is relevant to the question.
    Expects the input string to be a JSON with keys 'question' and 'context'.
    Returns: "relevant\n<short reason>" or "irrelevant\n<short reason>"
    """
    prompt_text = open("prompts/relevance_checker_prompt.txt", "r", encoding="utf-8").read()
    prompt = PromptTemplate.from_template(prompt_text)
    chain = LLMChain(llm=llm, prompt=prompt)

    def _run(payload: str) -> str:
        # be tolerant to format: accept raw question or minimal json
        question, context = "", ""
        if payload.strip().startswith("{"):
            try:
                import json as _json
                data = _json.loads(payload)
                question = data.get("question", "")
                context  = data.get("context", "")
            except Exception:
                question = payload
                context = ""
        else:
            question = payload

        out = chain.run({"question": question, "context": context}).strip()
        # Normalize first token defensively
        first = out.splitlines()[0].strip().lower()
        if first not in {"relevant", "irrelevant"}:
            # Default conservatively
            return "relevant\nAssuming relevance to avoid dropping useful info."
        return out

    return Tool.from_function(
        func=_run,
        name="ContextRelevanceChecker",
        description="Checks if provided context is relevant to the question."
    )
