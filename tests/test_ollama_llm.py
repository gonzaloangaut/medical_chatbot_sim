import io
import json
import unittest
from unittest.mock import Mock
from urllib.error import URLError

from app.chatbot.exceptions import GenerationError
from app.chatbot.ollama_llm import OllamaLLM, DEFAULT_OLLAMA_MODEL


class Response(io.BytesIO):
    pass


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.llm = OllamaLLM()
        self.llm._opener = Mock()

    def response(self, payload):
        self.llm._opener.open.return_value = Response(json.dumps(payload).encode())

    def test_contract(self):
        self.response({"message": {"role": "assistant", "content": " respuesta "},
                       "done": True, "done_reason": "stop", "eval_count": 2})
        messages = [{"role": "system", "content": "system"},
                    {"role": "user", "content": "question"}]
        self.assertEqual(self.llm.generate(messages), "respuesta")
        request = self.llm._opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], DEFAULT_OLLAMA_MODEL)
        self.assertEqual(payload["messages"], messages)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"], {
            "temperature": 0.0, "num_predict": 256, "num_ctx": 4096, "seed": 42,
        })
        self.assertEqual(payload["keep_alive"], "2m")

    def test_malformed(self):
        for p in ({}, [], {"error": "failed"}, {"done": False},
                  {"done": True, "message": {"role": "assistant", "content": ""}},
                  {"done": True, "message": {"role": "user", "content": "wrong"}}):
            self.response(p)
            with self.assertRaises(GenerationError):
                self.llm.generate([])

    def test_offline(self):
        self.llm._opener.open.side_effect = URLError("down")
        with self.assertRaises(GenerationError):
            self.llm.generate([])

    def test_explicit_local_model(self):
        with self.assertRaises(ValueError):
            OllamaLLM(model_name="anything-cloud")


if __name__ == "__main__":
    unittest.main()
