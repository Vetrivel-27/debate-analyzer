# core/llm_client.py
import os
from abc import ABC, abstractmethod
from groq import Groq


class BaseLLMClient(ABC):
    """
    Abstract interface for LLM backends.
    Swap provider by changing LLM_PROVIDER in .env.
    Nothing else in the codebase changes.
    """

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        ...


class GroqClient(BaseLLMClient):
    """
    Groq API client -- free, fast, no local RAM usage.
    Models available: llama3-8b-8192, llama3-70b-8192, mixtral-8x7b-32768
    """

    def __init__(self):
        self._client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self._model  = os.getenv("GROQ_MODEL", "llama3-8b-8192")

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content


def get_llm_client() -> BaseLLMClient:
    """
    Factory function -- reads LLM_PROVIDER from .env.
    Currently only Groq is supported.
    Add new providers here without changing anything else.
    """
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        return GroqClient()
    raise ValueError(
        f"Unknown LLM_PROVIDER: '{provider}'. "
        f"Supported: 'groq'. Add others in core/llm_client.py."
    )
