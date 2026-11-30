"""The prompt and the LLM that turns retrieved context into an answer."""

from functools import lru_cache

from llama_index.core.llms import ChatMessage, MessageRole

from rag_production_agent.config import get_settings, secret

# Bump the version whenever the wording changes, so eval results can be tied to a prompt.
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You answer questions using only the provided context. "
    "If the context does not contain the answer, say you don't know."
)


def build_prompt(question: str, contexts: list[str]) -> str:
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))
    return f"Context:\n{numbered}\n\nQuestion: {question}\nAnswer concisely using only the context above."


class LLM:
    """Thin wrapper so the rest of the app doesn't depend on a specific LLM library."""

    def __init__(self, chat_model):
        self._chat_model = chat_model

    def generate(self, question: str, contexts: list[str]) -> str:
        response = self._chat_model.chat(
            [
                ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
                ChatMessage(role=MessageRole.USER, content=build_prompt(question, contexts)),
            ]
        )
        return (response.message.content or "").strip()


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    if s.llm_provider == "azure":
        from llama_index.llms.azure_openai import AzureOpenAI

        return LLM(
            AzureOpenAI(
                engine=s.azure_openai_chat_deployment,
                azure_endpoint=s.azure_openai_endpoint,
                api_key=secret(s.azure_openai_api_key),
                api_version=s.azure_openai_api_version,
            )
        )

    from llama_index.llms.groq import Groq

    return LLM(Groq(model=s.groq_model, api_key=secret(s.groq_api_key)))
