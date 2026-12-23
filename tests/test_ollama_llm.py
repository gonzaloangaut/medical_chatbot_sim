import io
import json
import unittest
from unittest.mock import Mock
from urllib.error import URLError

from app.chatbot.exceptions import GenerationError
from app.chatbot.ollama_llm import OllamaLLM, DEFAULT_OLLAMA_MODEL, parse_llm_backend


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
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual(payload["options"]["num_predict"], 256)
        self.assertEqual(self.llm.last_response_metadata["eval_count"], 2)

    def test_malformed(self):
        for p in ({}, [], {"error": "failed"}, {"done": False},
                  {"done": True, "message": {"role": "assistant", "content": ""}},
                  {"done": True, "message": {"role": "user", "content": "wrong"}}):
            self.response(p)
            with self.assertRaises(GenerationError):
                self.llm.generate([])
            self.assertIsNone(self.llm.last_response_metadata)

    def test_offline(self):
        self.llm._opener.open.side_effect = URLError("down")
        with self.assertRaises(GenerationError):
            self.llm.generate([])

    def test_explicit_local_model_and_backend(self):
        with self.assertRaises(ValueError):
            OllamaLLM(model_name="anything-cloud")
        self.assertEqual(parse_llm_backend("transformers"), "transformers")
        self.assertEqual(parse_llm_backend("ollama"), "ollama")
        with self.assertRaises(ValueError):
            parse_llm_backend("unknown")


class DiagnosticTests(unittest.TestCase):
    def test_gate_rejection_does_not_hide_generation_in_diagnostic(self):
        from app.chatbot.models import Chunk, RetrievedChunk
        from evaluation.run_model_smoke import diagnose_context

        chunk = Chunk("c", "d", "title", "source", "url", "section", "evidence")
        llm = Mock()
        llm.generate.side_effect = ['{"status":"INSUFFICIENT"}', "respuesta"]
        llm.last_response_metadata = None
        result = diagnose_context(llm, "question", [RetrievedChunk(chunk, 0.5)])
        self.assertEqual(result["gate_decision"], "INSUFFICIENT")
        self.assertEqual(result["ungated"]["response"], "respuesta")
        self.assertEqual(llm.generate.call_count, 2)

    def test_empty_context_does_not_call_model(self):
        from evaluation.run_model_smoke import diagnose_context

        llm = Mock()
        result = diagnose_context(llm, "question", [])
        self.assertEqual(result["gate_decision"], "NO_CONTEXT")
        llm.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
