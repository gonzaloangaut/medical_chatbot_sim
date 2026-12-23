import os

from app.api import create_app
from app.chatbot.chunking import chunk_documents
from app.chatbot.conversation import ConversationalMedicalAssistance
from app.chatbot.evidence import (
    BinaryEvidenceGate,
    parse_evidence_gate_enabled,
    parse_zero_one_setting,
)
from app.chatbot.knowledge import load_documents
from app.chatbot.ollama_llm import (
    DEFAULT_OLLAMA_MODEL, OllamaLLM, parse_llm_backend,
)
from app.chatbot.retrieval import SemanticRetriever
from app.chatbot.service import MedicalAssistance
from app.chatbot.partial_evidence import (
    PartialMedicalAssistance, TernaryEvidenceGate, parse_evidence_gate_mode,
)

# Load structured knowledge documents
documents = load_documents()

# Split documents into retrievable chunks
chunks = chunk_documents(documents)

# Load retriever and ingest chunks
retriever = SemanticRetriever()
retriever.ingest_chunks(chunks)

# Explicitly opt in to the experimental gate; default behavior stays unchanged.
use_evidence_gate = parse_evidence_gate_enabled(
    os.getenv("MEDICAL_EVIDENCE_GATE_ENABLED", "0")
)
gate_mode = parse_evidence_gate_mode(os.getenv("MEDICAL_EVIDENCE_GATE_MODE", "binary"))
if gate_mode == "ternary" and not use_evidence_gate:
    raise ValueError("The ternary mode requires MEDICAL_EVIDENCE_GATE_ENABLED=1.")
backend = parse_llm_backend(os.getenv("MEDICAL_LLM_BACKEND", "transformers"))
default_model = (
    DEFAULT_OLLAMA_MODEL if backend == "ollama" else
    "Qwen/Qwen2.5-1.5B-Instruct" if use_evidence_gate else
    "Qwen/Qwen2.5-0.5B-Instruct"
)
model_name = os.getenv("MEDICAL_LLM_MODEL", default_model)

# Preserve historical sampling when the gate is off, and use the pilot's
# greedy decoding when it is on. Explicitly pin both values in A/B comparisons.
do_sample = parse_zero_one_setting(
    os.getenv("MEDICAL_LLM_DO_SAMPLE", "0" if use_evidence_gate else "1"),
    "MEDICAL_LLM_DO_SAMPLE",
)

# Share one model instance for gate and answer generation when enabled.
if backend == "ollama":
    llm = OllamaLLM(model_name=model_name, do_sample=do_sample)
else:
    from app.chatbot.llm import QwenLLM

    llm = QwenLLM(model_name=model_name, do_sample=do_sample)
if use_evidence_gate and gate_mode == "ternary":
    evidence_gate = TernaryEvidenceGate(llm)
    service_class = PartialMedicalAssistance
else:
    evidence_gate = BinaryEvidenceGate(llm) if use_evidence_gate else None
    service_class = (
        MedicalAssistance if use_evidence_gate else ConversationalMedicalAssistance
    )

# Load the chatbot
bot = service_class(
    llm=llm,
    retriever=retriever,
    evidence_gate=evidence_gate,
)

# Create the FastAPI app
app = create_app(bot)
