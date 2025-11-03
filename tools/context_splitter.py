\
import json
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.tools import Tool

def build_context_splitter_tool(llm):
    """
    Splits a message into {background, question} JSON blob.
    """
    prompt_text = open("prompts/context_splitter_prompt.txt", "r", encoding="utf-8").read()
    prompt = PromptTemplate.from_template(prompt_text)
    chain = LLMChain(llm=llm, prompt=prompt)

    def _run(user_input: str) -> str:
        raw = chain.run({"input": user_input}).strip()
        try:
            data = json.loads(raw)
            # sanitize
            bg = data.get("background", "")
            q  = data.get("question", "")
            return json.dumps({"background": bg, "question": q}, ensure_ascii=False)
        except Exception:
            # Fallback heuristic
            return json.dumps({"background": user_input, "question": user_input}, ensure_ascii=False)

    return Tool.from_function(
        func=_run,
        name="ContextSplitter",
        description="Splits a mixed message into JSON with background and question."
    )
