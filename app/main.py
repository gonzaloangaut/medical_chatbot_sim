"""Composition root: assemble the local educational chatbot once at startup."""

import os

from app.api import create_app
from app.chatbot.chunking import chunk_documents
from app.chatbot.knowledge import load_documents
from app.chatbot.ollama_llm import DEFAULT_OLLAMA_MODEL, OllamaLLM
from app.chatbot.retrieval import SemanticRetriever
from app.chatbot.service import MedicalAssistance


def build_bot():
    llm = OllamaLLM(model_name=os.getenv("MEDICAL_LLM_MODEL", DEFAULT_OLLAMA_MODEL))
    documents = load_documents()
    chunks = chunk_documents(documents)
    if not chunks:
        raise RuntimeError("The knowledge base has no retrievable chunks.")

    retriever = SemanticRetriever()
    retriever.ingest_chunks(chunks)
    return MedicalAssistance(llm=llm, retriever=retriever)


bot = build_bot()
app = create_app(bot)
