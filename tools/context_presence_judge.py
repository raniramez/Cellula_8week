\
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.tools import Tool

def build_context_presence_tool(llm):
    """
    Wraps an LLMChain in a LangChain Tool that returns either:
      - "context_provided"
      - "context_missing"
    """
    prompt_text = open("prompts/context_judge_prompt.txt", "r", encoding="utf-8").read()
    prompt = PromptTemplate.from_template(prompt_text)
    chain = LLMChain(llm=llm, prompt=prompt)

    def _run(user_input: str) -> str:
        out = chain.run({"input": user_input}).strip().lower()
        if "context_provided" in out:
            return "context_provided"
        if "context_missing" in out:
            return "context_missing"
        # Fallback: be conservative
        return "context_missing"

    return Tool.from_function(
        func=_run,
        name="ContextPresenceJudge",
        description="Checks whether the user's message includes background context."
    )
