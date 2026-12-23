"""Local quantized Qwen generation via the host Ollama API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler, ProxyHandler, Request, build_opener,
)

from app.chatbot.exceptions import GenerationError


DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
LOCAL_MODELS = frozenset({
    DEFAULT_OLLAMA_MODEL,
    "qwen2.5:3b-instruct-q4_K_M",
})
CHAT_URL = "http://127.0.0.1:11434/api/chat"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OllamaLLM:
    """Implement the existing generate(messages) contract using local Ollama.

    Restrict generation to explicitly named local models, disable proxies
    and redirects, and never fall back to a hosted endpoint or another model.
    """

    def __init__(self, model_name=DEFAULT_OLLAMA_MODEL):
        if model_name not in LOCAL_MODELS:
            raise ValueError("Select an explicit supported local Qwen GGUF tag.")
        self.model_name = model_name
        self.options = {
            "num_ctx": 4096,
            "num_predict": 256,
            "temperature": 0.0,
            "seed": 42,
        }
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def generate(self, messages):
        request = Request(
            CHAT_URL,
            data=json.dumps({
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "keep_alive": "2m",
                "options": self.options,
            }, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=600) as response:
                payload = json.load(response)
            if not isinstance(payload, dict) or payload.get("error"):
                raise ValueError("Ollama returned an error or invalid response.")
            if payload.get("done") is not True:
                raise ValueError("Ollama returned an incomplete response.")
            message = payload["message"]
            if message.get("role") != "assistant":
                raise ValueError("Unexpected message role.")
            content = message["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty or invalid generated text.")
            return content.strip()
        except (HTTPError, URLError, OSError, TimeoutError, ValueError,
                KeyError, TypeError, AttributeError) as error:
            raise GenerationError(
                "Local Ollama generation failed; check the service and model tag."
            ) from error
