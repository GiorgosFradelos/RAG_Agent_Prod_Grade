from types import SimpleNamespace

from llama_index.core.llms import MessageRole

from rag_production_agent.llm import LLM, build_prompt


# -------- test -- build_prompt()
def test_prompt_is_building_propperly():
    prompt = build_prompt("What is the dose?", ["The dose is 0.25 mg", "Store it in the fridge"])
    assert "What is the dose?" in prompt
    assert "[1] The dose is 0.25 mg" in prompt
    assert "[2] Store it in the fridge" in prompt


class FakeChatModel:
    def __init__(self, reply="fake answer"):
        self.reply = reply
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


def test_llm_sends_the_system_prompt_then_the_question():
    test_chat_model = FakeChatModel()
    llm = LLM(test_chat_model)
    answer = llm.generate("What is the dose?", ["The dose is 0.25 mg"])

    messages = test_chat_model.calls[0]

    assert messages[0].role == MessageRole.SYSTEM
    assert messages[1].role == MessageRole.USER
    assert answer == "fake answer"


def test_llm_strips_whitespace_from_the_answer():
    llm = LLM(FakeChatModel(reply="  0.25 mg \n"))

    answer = llm.generate("What is the dose?", ["The dose is 0.25 mg"])

    assert answer == "0.25 mg"


def test_llm_returns_empty_text_when_the_model_replies_nothing():
    llm = LLM(FakeChatModel(reply=None))

    answer = llm.generate("What is the dose?", ["The dose is 0.25 mg"])

    assert answer == ""
