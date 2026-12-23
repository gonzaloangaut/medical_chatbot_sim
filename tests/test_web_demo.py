"""Exercise the static web application and original API without real models."""
import unittest

from fastapi.testclient import TestClient

from app.api import create_app
from app.chatbot.exceptions import GenerationError
from app.chatbot.models import AssistantResponse, Source


class FakeBot:
    def __init__(self):
        self.history = None

    def generate_response(self, history):
        self.history = history
        return AssistantResponse("Prueba", [
            Source("Document", "Section", "Source", "https://example.com")
        ])


class WebDemoTests(unittest.TestCase):
    def setUp(self):
        self.bot = FakeBot()
        self.client = TestClient(create_app(self.bot))

    def test_index_serves_spanish_chat(self):
        result = self.client.get("/")
        self.assertEqual(result.status_code, 200)
        self.assertIn("text/html", result.headers["content-type"])
        self.assertIn('id="chat-form"', result.text)
        self.assertIn('id="messages"', result.text)
        self.assertIn("no validado clínicamente", result.text)
        self.assertIn("/static/chat.js", result.text)
        self.assertIsNone(self.bot.history)

    def test_static_files_are_served(self):
        for path in ("/static/style.css", "/static/chat.js"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/static/missing.js").status_code, 404)

    def test_existing_endpoints_and_history_contract(self):
        messages = [
            {"role": "user", "content": "¿Cómo solicito mi historia clínica?"},
            {"role": "assistant", "content": "Un ejemplo anterior."},
            {"role": "user", "content": "¿Cuánto demora?"},
        ]
        result = self.client.post("/predict", json={"messages": messages})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.bot.history, messages)
        self.assertEqual(result.json()["response"], "Prueba")
        self.assertEqual(result.json()["sources"][0]["section"], "Section")
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/docs").status_code, 200)

    def test_error_still_returns_503(self):
        class FailingBot:
            def generate_response(self, _history):
                raise GenerationError("offline")

        client = TestClient(create_app(FailingBot()))
        result = client.post("/predict", json={"messages": [{"content": "hola"}]})
        self.assertEqual(result.status_code, 503)

    def test_webroutes_do_not_pollute_api_schema(self):
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(set(schema["paths"]), {"/predict", "/health"})


if __name__ == "__main__":
    unittest.main()
