"""Evaluate a ternary-gate + focused-prompt candidate on the frozen dev split.

Replay the identical retrieved context, generating only the new candidate.
The historical baseline and binary rows are copied verbatim and explicitly
identified as historical latency observations, not a joint randomized run.
The holdout is intentionally not accepted by this development-only runner.
"""

import argparse
import importlib.metadata
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from evaluation.annotate_end_to_end import (
    CANDIDATE_VARIANTS, LEGACY_VARIANTS, validate_annotations, variant_names,
)
from evaluation.run_end_to_end import (
    CONFIG, DATA, MODEL, OUT, FrozenRetriever, RecordingLLM,
    check_catalog, code_hashes, current_commit, fingerprint, load_cases,
    read_json, require, sha256, validate_review, write_new,
)


CANDIDATE = CANDIDATE_VARIANTS[-1]
CHANGED_EXISTING = {"app/chatbot/evidence.py", "app/chatbot/service.py"}
ADDED = {"app/chatbot/partial_evidence.py"}


def package_versions():
    return {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("torch", "transformers", "sentence-transformers")
    }


def run_candidate_variant(query, chunks, llm):
    from app.chatbot.evidence import EvidenceOutputError
    from app.chatbot.partial_evidence import (
        PartialMedicalAssistance, TernaryEvidenceGate, parse_ternary_decision,
    )

    generator = RecordingLLM(llm)
    gate_llm = RecordingLLM(llm)
    service = PartialMedicalAssistance(
        generator, FrozenRetriever(query, chunks), TernaryEvidenceGate(gate_llm)
    )
    start = time.perf_counter()
    try:
        row = asdict(service.generate_response([{"role": "user", "content": query}]))
        row["status"] = "ok"
    except Exception as exc:
        row = {"status": "error", "error": f"{type(exc).__name__}: {exc}",
               "response": None, "sources": []}
    row.update(service_seconds=time.perf_counter() - start,
               generator_calls=generator.calls, gate_calls=gate_llm.calls,
               gate_decision="NO_CONTEXT" if not chunks else None)
    if gate_llm.calls and "raw" in gate_llm.calls[0]:
        try:
            row["gate_decision"] = parse_ternary_decision(gate_llm.calls[0]["raw"])
        except EvidenceOutputError:
            row["gate_decision"] = "INVALID_OUTPUT"
    return row


def load_reference(reference_dir):
    prepared_path = reference_dir / "prepared.json"
    reviewed_path = reference_dir / "reviewed.json"
    raw_path = reference_dir / "raw.json"
    annotation_path = reference_dir / "annotations.json"
    prepared, review, raw, annotations = map(
        read_json, (prepared_path, reviewed_path, raw_path, annotation_path)
    )
    require(prepared["split"] == review["split"] == raw["split"] == "dev",
            "The candidate runner accepts only the frozen development split")
    require(variant_names(raw) == LEGACY_VARIANTS, "Expected original A/B run")
    require(raw["prepared_sha256"] == sha256(prepared_path),
            "Historical prepared file hash mismatch")
    require(raw["reviewed_sha256"] == sha256(reviewed_path),
            "Historical review hash mismatch")
    require(annotations["raw_sha256"] == sha256(raw_path)
            and annotations["reviewed_sha256"] == sha256(reviewed_path),
            "Historical annotations hash mismatch")
    validate_review(prepared, review)
    validate_annotations(raw, review, annotations)
    require(prepared["config"] == raw["config"] == CONFIG,
            "Historical and candidate inference configurations differ")
    require(prepared["catalog_sha256"] == sha256(DATA / "chunk_catalog.json"),
            "The frozen knowledge catalog changed")
    require(prepared["dataset_sha256"] == sha256(DATA / "end_to_end_dev.json"),
            "The dev manifest changed")
    require(prepared["question_fingerprint"] == fingerprint(load_cases("dev")),
            "The development questions changed")
    old, current = raw["code_sha256"], code_hashes()
    require(old == prepared["code_sha256"], "Historical code hashes differ")
    require(set(current) == set(old) | ADDED, "Unexpected added/removed chatbot files")
    require(all(current[k] == v for k, v in old.items() if k not in CHANGED_EXISTING),
            "Unrelated chatbot files changed; comparison is not controlled")
    require(raw["versions"] == package_versions(), "Package versions differ from A/B run")
    require(raw["python"] == platform.python_version(), "Python version differs from A/B run")
    return prepared, review, raw, {
        "prepared_sha256": sha256(prepared_path),
        "reviewed_sha256": sha256(reviewed_path),
        "reference_raw_sha256": sha256(raw_path),
        "reference_annotations_sha256": sha256(annotation_path),
        "reference_code_sha256": old,
    }


def run(reference_dir, output_dir):
    require(not output_dir.exists(), "Output directory already exists; preserve historical runs")
    prepared, reviewed, reference, provenance = load_reference(reference_dir)
    chunks, _ = check_catalog()
    byid = {c.chunk_id: c for c in chunks}
    from app.chatbot.llm import QwenLLM
    from app.chatbot.models import RetrievedChunk

    llm = QwenLLM(model_name=MODEL, do_sample=False)
    revision = getattr(llm.model.config, "_commit_hash", None)
    require(revision == reference.get("model_revision"),
            "Model revision differs from historical reference")
    current_hashes = code_hashes()
    before = {c["case_id"]: c for c in reference["cases"]}
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("prepared.json", "reviewed.json"):
        # Byte-identical copies for reproducibility and score's hash checks.
        with (output_dir / name).open("xb") as stream:
            stream.write((reference_dir / name).read_bytes())
    require(sha256(output_dir / "prepared.json") == provenance["prepared_sha256"]
            and sha256(output_dir / "reviewed.json") == provenance["reviewed_sha256"],
            "Prepared/review files changed during copying")
    # Preserve exact reference files for the scorer to verify historical
    # annotations rather than inadvertently rescoring the two old arms.
    reference_copy = output_dir / "reference"
    reference_copy.mkdir()
    for name in ("raw.json", "annotations.json"):
        with (reference_copy / name).open("xb") as stream:
            stream.write((reference_dir / name).read_bytes())
    require(sha256(reference_copy / "raw.json") == provenance["reference_raw_sha256"]
            and sha256(reference_copy / "annotations.json") == provenance["reference_annotations_sha256"],
            "Reference artifacts changed during copying")
    rows = []
    with (output_dir / "raw.jsonl").open("x", encoding="utf-8") as journal:
        for case in reviewed["cases"]:
            cid = case["case_id"]
            accepted = [
                RetrievedChunk(byid[x["chunk_id"]],
                               x["score"] if x["score"] is not None else 0.0)
                for x in case["context"]
            ]
            legacy = before[cid]
            new = run_candidate_variant(case["query"], accepted, llm)
            row = {"case_id": cid,
                   "execution_order": [*legacy["execution_order"], CANDIDATE],
                   "variants": {**legacy["variants"], CANDIDATE: new}}
            rows.append(row)
            journal.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            journal.flush()
            print(f"{cid} complete", flush=True)
    require(code_hashes() == current_hashes, "Chatbot source changed during inference")
    write_new(output_dir / "raw.json", {
        **provenance, "split": "dev", "config": CONFIG,
        "variant_names": list(CANDIDATE_VARIANTS),
        "variant_origins": {
            "baseline": "historical_reference", "evidence_gate": "historical_reference",
            CANDIDATE: "new_inference",
        },
        "comparison_note": "Legacy latencies are historical; arms were not rerun together.",
        "commit": current_commit(), "code_sha256": current_hashes,
        "candidate_policy": "ternary_gate_and_focused_generation_prompt_v1",
        "versions": package_versions(), "python": platform.python_version(),
        "model_revision": revision, "cases": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=OUT / "dev")
    parser.add_argument("--output-dir", type=Path, default=OUT / "dev_candidate")
    args = parser.parse_args()
    run(args.reference_dir, args.output_dir)


if __name__ == "__main__":
    main()
