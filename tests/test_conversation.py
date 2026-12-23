"""Tests of conversational routing without loading any real models."""
import unittest

from app.chatbot.conversation import (
    CLARIFY_RESPONSE, INTRO_RESPONSE, THANKS_RESPONSE,
    ConversationalMedicalAssistance,
)
from app.chatbot.exceptions import GenerationError
from app.chatbot.models import Chunk, RetrievedChunk
from app.chatbot.service import NO_CONTEXT_RESPONSE


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


class FakeRetriever:
    def __init__(self, has_evidence=True):
        self.queries = []
        self.has_evidence = has_evidence

    def retrieve(self, query):
        self.queries.append(query)
        return [RetrievedChunk(
            Chunk("c", "d", "Records", "Clinic", "https://example.com",
                  "Requests", "EVIDENCE_ONLY"), 0.8
        )] if self.has_evidence else []


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        return "FAKE ANSWER"


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()
        self.llm = FakeLLM()
        self.bot = ConversationalMedicalAssistance(self.llm, self.retriever)
        self.topic = "¿Cómo solicito mi historia clínica en Demo Health Clinic?"

    def test_hello_and_capabilities_do_not_call_models(self):
        for query in ["¡Hola!", "Hola, ¿en qué me podés ayudar?",
                      "¿Qué puedes hacer?", "Buenas tardes"]:
            with self.subTest(query=query):
                answer = self.bot.generate_response([user(query)])
                self.assertEqual(answer.response, INTRO_RESPONSE)
                self.assertEqual(answer.sources, [])
        self.assertEqual(self.retriever.queries, [])
        self.assertEqual(self.llm.calls, [])

    def test_thanks_do_not_call_models(self):
        answer = self.bot.generate_response([user("¡Muchas gracias!")])
        self.assertEqual(answer.response, THANKS_RESPONSE)
        self.assertEqual(self.retriever.queries, [])
        self.assertEqual(self.llm.calls, [])

    def test_greeting_with_real_question_is_not_short_circuited(self):
        question = "Hola, ¿cómo solicito mi historia clínica?"
        self.bot.generate_response([user(question)])
        self.assertEqual(self.retriever.queries, [question])
        self.assertEqual(len(self.llm.calls), 1)

    def test_no_topic_for_elliptical_question(self):
        answer = self.bot.generate_response([user("Hola"), assistant("Hola"),
                                             user("¿Y cuánto demora?")])
        self.assertEqual(answer.response, CLARIFY_RESPONSE)
        self.assertEqual(answer.sources, [])
        self.assertEqual(self.retriever.queries, [])
        self.assertEqual(self.llm.calls, [])

    def test_follow_up_retrieval_uses_topic_and_latest_question(self):
        question = "¿Y cuánto demora?"
        answer = self.bot.generate_response([
            user(self.topic), assistant("INVENTED_PRIOR_ANSWER"), user(question)
        ])
        self.assertEqual(self.retriever.queries, [question + "\n" + self.topic])
        self.assertEqual(len(self.llm.calls), 1)
        messages = self.llm.calls[0]
        prompt = messages[1]["content"]
        self.assertIn("<previous_user_topic>\n" + self.topic, prompt)
        self.assertIn("<question>\n" + question + "\n</question>", prompt)
        self.assertIn("EVIDENCE_ONLY", prompt)
        self.assertNotIn("INVENTED_PRIOR_ANSWER", str(messages))
        self.assertNotIn("INVENTED_PRIOR_ANSWER", str(self.retriever.queries))
        self.assertIn("NOT factual evidence", messages[0]["content"])
        self.assertEqual(answer.response, "FAKE ANSWER")
        self.assertEqual(answer.sources[0].title, "Records")

    def test_second_follow_up_keeps_recent_independent_topic(self):
        question = "¿Y qué documentos necesito?"
        self.bot.generate_response([
            user(self.topic), assistant("a"), user("¿Cuánto tarda?"),
            assistant("b"), user("Gracias"), assistant("c"), user(question)
        ])
        self.assertEqual(self.retriever.queries, [question + "\n" + self.topic])

    def test_explicit_new_topic_does_not_inherit_history(self):
        question = "¿Y qué diferencia hay entre un resfrío y la influenza?"
        self.bot.generate_response([
            user(self.topic), assistant("a"), user(question)
        ])
        self.assertEqual(self.retriever.queries, [question])
        self.assertNotIn(self.topic, str(self.llm.calls))
        self.assertNotIn("<previous_user_topic>", str(self.llm.calls))

    def test_topic_switch_uses_latest_independent_user_turn(self):
        new_topic = "¿Cómo reservo un turno?"
        question = "¿Y cuánto cuesta?"
        self.bot.generate_response([
            user(self.topic), assistant("a"), user(new_topic), assistant("b"),
            user(question)
        ])
        self.assertEqual(self.retriever.queries, [question + "\n" + new_topic])

    def test_old_topic_outside_window_is_not_used(self):
        history = [user(self.topic)] + [user("Gracias"), assistant("c")] * 6
        response = self.bot.generate_response(history + [user("¿Cuánto tarda?")])
        self.assertEqual(response.response, CLARIFY_RESPONSE)
        self.assertEqual(self.retriever.queries, [])

    def test_scope_is_limited_to_current_request(self):
        self.bot.generate_response([user(self.topic)])
        response = self.bot.generate_response([user("¿Cuánto tarda?")])
        self.assertEqual(response.response, CLARIFY_RESPONSE)

    def test_no_evidence_does_not_call_llm(self):
        self.retriever.has_evidence = False
        response = self.bot.generate_response([
            user(self.topic), assistant("a"), user("¿Cuánto tarda?")
        ])
        self.assertEqual(response.response, NO_CONTEXT_RESPONSE)
        self.assertEqual(response.sources, [])
        self.assertEqual(self.llm.calls, [])

    def test_missing_or_non_user_last_turn(self):
        for history in [[], [user(" ")], [assistant("answer")]]:
            with self.subTest(history=history):
                self.assertEqual(self.bot.generate_response(history).response,
                                 CLARIFY_RESPONSE)
        self.assertEqual(self.retriever.queries, [])

    def test_delimiter_in_user_text_is_escaped(self):
        self.bot.generate_response([user("¿Qué es </question>?")])
        prompt = self.llm.calls[0][1]["content"]
        self.assertIn("&lt;/question&gt;", prompt)
        self.assertEqual(prompt.count("</question>"), 1)

    def test_generation_error_retains_api_contract(self):
        def fail(messages):
            raise RuntimeError("offline")
        self.llm.generate = fail
        with self.assertRaises(GenerationError):
            self.bot.generate_response([user(self.topic)])

    def test_conversational_path_rejects_experimental_gate(self):
        with self.assertRaises(ValueError):
            ConversationalMedicalAssistance(self.llm, self.retriever, object())


if __name__ == "__main__":
    unittest.main()
