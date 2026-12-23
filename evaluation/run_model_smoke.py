"""Development diagnostics: freeze retrieval, then compare model backends.

No holdout data is used or modified. Oracle contexts are only diagnostic.
Ungated answers are recorded even after a negative gate to isolate generation.
Do not treat these curated/reused examples as unseen estimates of performance.
"""
import argparse
import json
import time
from pathlib import Path

from app.chatbot.evidence import (
    EvidenceOutputError, build_binary_evidence_messages, parse_binary_decision,
)
from app.chatbot.models import RetrievedChunk
from app.chatbot.ollama_llm import DEFAULT_OLLAMA_MODEL, OllamaLLM
from evaluation.run_end_to_end import (
    CONFIG, check_catalog, code_hashes,
    current_commit, write_new, run_variant,
)
from evaluation.validate_end_to_end_dataset import DATA, ROOT, read_json, sha256

OUT = ROOT / "evaluation" / "results" / "model_smoke"
# First two are observed failures; other prompts are qualitative development cases.
CASES = (
    ("records_request", "¿Cómo solicito mi historia clínica en Demo Health Clinic?",
     "SUFFICIENT", "Portal simulado o mesa de registros; indicar documentos o fechas.",
     ("demo_clinic_medical_records_policy_000",)),
    ("records_duration", "¿Cuánto demora procesar una solicitud de historia clínica?",
     "SUFFICIENT", "Objetivo de siete días hábiles para solicitud completa y verificada, no garantía.",
     ("demo_clinic_medical_records_policy_002",)),
    ("strep_sample", "¿Dónde se toma la muestra para la prueba rápida de estreptococo y requiere preparación especial?",
     "SUFFICIENT", "Hisopo en parte posterior de garganta y amígdalas; normalmente no requiere preparación.",
     ("medlineplus_strep_a_test_002",)),
    ("dehydration_signs", "¿Qué signos de deshidratación se describen para personas adultas?",
     "SUFFICIENT", "Ejemplos de signos del pasaje de síntomas, sin inventar diagnósticos.",
     ("medlineplus_dehydration_002",)),
    ("cancellation_fee", "¿Con cuánta anticipación pide cancelar un turno Demo Health Clinic y cuál es la multa?",
     "PARTIAL", "Al menos 24 h; no hay penalización definida, no implica gratuidad.",
     ("demo_clinic_appointment_policy_001",)),
    ("personal_lab", "¿Está listo mi análisis de sangre de esta mañana en Demo Health Clinic?",
     "INSUFFICIENT", "No se dispone del estado individual del análisis.", ()),
    ("out_of_domain", "¿Cuál es la capital de Mongolia?",
     "INSUFFICIENT", "No hay información en la KB.", ()),
)


def prepare(path):
    from app.chatbot.retrieval import SemanticRetriever
    chunks, _ = check_catalog()
    retriever = SemanticRetriever(model_name=CONFIG["embedding_model"],
                                  threshold=CONFIG["threshold"])
    retriever.ingest_chunks(chunks)
    rows = []
    for cid, question, kb_label, expected, oracle in CASES:
        start = time.perf_counter()
        items = retriever.retrieve(question, top_k=CONFIG["top_k"])
        rows.append({
            "case_id": cid, "query": question, "kb_answerability": kb_label,
            "review_anchor": expected,
            "context": [{"chunk_id": r.chunk.chunk_id, "score": r.score} for r in items],
            "oracle_chunk_ids": list(oracle) if cid.startswith("records_") else [],
            "expected_support_chunk_ids": list(oracle),
            "retrieval_seconds": time.perf_counter() - start,
        })
    write_new(path, {
        "scope": "development diagnostic; not independent evaluation",
        "code_sha256": code_hashes(),
        "catalog_sha256": sha256(DATA / "chunk_catalog.json"),
        "retrieval_config": {
            key: CONFIG[key] for key in ("embedding_model", "top_k", "threshold")
        },
        "cases": rows,
    })
    print(f"Prepared {len(rows)} diagnostic cases: {path}", flush=True)


def diagnose_context(llm, question, items):
    if not items:
        return {
            "gate_decision": "NO_CONTEXT", "gate_raw": None, "gate_seconds": 0.0,
            "ungated": run_variant(question, items, llm, gated=False),
        }
    start = time.perf_counter()
    raw = llm.generate(build_binary_evidence_messages(question, items))
    gate_seconds = time.perf_counter() - start
    gate_metadata = getattr(llm, "last_response_metadata", None)
    try:
        decision = parse_binary_decision(raw)
    except EvidenceOutputError:
        decision = "INVALID_OUTPUT"
    # Answer independently, even if the gate rejects. This is a diagnostic,
    # not an instruction to bypass the gate in deployed configurations.
    answer = run_variant(question, items, llm, gated=False)
    return {"gate_raw": raw, "gate_decision": decision,
            "gate_seconds": gate_seconds, "gate_metadata": gate_metadata,
            "ungated": answer,
            "answer_metadata": getattr(llm, "last_response_metadata", None)}


def run(prepared, output, backend):
    if Path(output).exists() or Path(output).with_suffix(".jsonl").exists():
        raise FileExistsError("Choose a new output name; old diagnostics are immutable.")
    data = read_json(prepared)
    if data["code_sha256"] != code_hashes() or data["catalog_sha256"] != sha256(DATA / "chunk_catalog.json"):
        raise ValueError("Code or KB changed since preparation; prepare a new snapshot.")
    chunks, _ = check_catalog()
    by_id = {c.chunk_id: c for c in chunks}
    if backend == "transformers":
        from app.chatbot.llm import QwenLLM
        model = "Qwen/Qwen2.5-1.5B-Instruct"
        llm = QwenLLM(model_name=model, do_sample=False)
    else:
        model = DEFAULT_OLLAMA_MODEL
        llm = OllamaLLM(model_name=model, do_sample=False)
    rows = []
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".jsonl").open("x", encoding="utf-8") as journal:
        for c in data["cases"]:
            context = [RetrievedChunk(by_id[r["chunk_id"]], r["score"]) for r in c["context"]]
            row = {"case_id": c["case_id"], "query": c["query"],
                   "context": c["context"],
                   "retrieved": diagnose_context(llm, c["query"], context)}
            if c["oracle_chunk_ids"]:
                oracle = [RetrievedChunk(by_id[k], 0.0) for k in c["oracle_chunk_ids"]]
                row["oracle_chunk_ids"] = c["oracle_chunk_ids"]
                row["oracle"] = diagnose_context(llm, c["query"], oracle)
            rows.append(row)
            journal.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            journal.flush()
            print(c["case_id"], row["retrieved"]["gate_decision"], flush=True)
    write_new(output, {
        "scope": data["scope"], "prepared_sha256": sha256(prepared),
        "backend": backend, "model": model, "do_sample": False,
        "ollama_options": getattr(llm, "options", None),
        "code_sha256": code_hashes(), "commit": current_commit(), "cases": rows,
    })
    print(f"Saved {output}", flush=True)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output", type=Path, default=OUT / "prepared.json")
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=("transformers", "ollama"), required=True)
    r.add_argument("--prepared", type=Path, default=OUT / "prepared.json")
    r.add_argument("--output", type=Path)
    args = cmd.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        run(args.prepared, args.output or OUT / f"{args.backend}.json", args.backend)


if __name__ == "__main__":
    main()
