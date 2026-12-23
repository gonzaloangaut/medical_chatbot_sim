"""Offline regression tests for the third experimental policy and scorer."""

import copy
import json
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from pathlib import Path

from app.chatbot.evidence import EvidenceOutputError, parse_binary_decision
from app.chatbot.models import Chunk, RetrievedChunk
from app.chatbot.partial_evidence import (
    FOCUSED_ANSWER_PROMPT, TERNARY_POLICY,
    PartialMedicalAssistance, TernaryEvidenceGate,
    parse_evidence_gate_mode, parse_ternary_decision,
)
from app.chatbot.service import NO_CONTEXT_RESPONSE, SYSTEM_PROMPT
from evaluation.annotate_end_to_end import (
    CANDIDATE_VARIANTS, blind_rows, check_reference_annotations, make_template, summarize, validate_annotations,
)
from evaluation.run_end_to_end import FrozenRetriever, run_variant, sha256
from evaluation import run_partial_candidate as candidate_runner
from evaluation.run_partial_candidate import run_candidate_variant


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return result


def context():
    return [RetrievedChunk(Chunk(
        chunk_id="x", document_id="d", title="T", source="S",
        source_url="https://example.org", section="Sec",
        content="Fact in the passage."
    ), 0.8)]


class PartialGateTests(unittest.TestCase):
    def test_ternary_labels_and_fence(self):
        for status in ("SUFFICIENT", "PARTIAL", "INSUFFICIENT"):
            self.assertEqual(parse_ternary_decision(json.dumps({"status": status})), status)
        self.assertEqual(parse_ternary_decision(' ```json\n{"status":"PARTIAL"}\n``` '),
                         "PARTIAL")

    def test_invalid_rejected(self):
        for raw in (None, 'PARTIAL', '[]', '{"status":"partial"}',
                    '{"status":"PARTIAL","extra":1}',
                    '{"status":"PARTIAL","status":"SUFFICIENT"}',
                    '{"status":null}', '{"status":[]}',
                    '{"status":"PARTIAL"} extra'):
            with self.subTest(raw=raw):
                with self.assertRaises(EvidenceOutputError):
                    parse_ternary_decision(raw)

    def test_binary_remains_strict(self):
        self.assertEqual(parse_binary_decision('{"status":"SUFFICIENT"}'), "SUFFICIENT")
        self.assertEqual(parse_binary_decision('{"status":"INSUFFICIENT"}'), "INSUFFICIENT")
        with self.assertRaises(EvidenceOutputError):
            parse_binary_decision('{"status":"PARTIAL"}')

    def test_candidate_allows_sufficient_and_partial(self):
        for label in ("SUFFICIENT", "PARTIAL"):
            with self.subTest(label=label):
                llm = FakeLLM([json.dumps({"status": label}), "Respuesta."])
                result = run_candidate_variant("q", context(), llm)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["response"], "Respuesta.")
                self.assertEqual(result["gate_decision"], label)
                self.assertEqual(len(result["gate_calls"]), 1)
                self.assertEqual(len(result["generator_calls"]), 1)
                self.assertEqual(llm.calls[0][0]["content"], TERNARY_POLICY)
                self.assertEqual(llm.calls[1][0]["content"], FOCUSED_ANSWER_PROMPT)
                self.assertIn("Fact in the passage.", llm.calls[1][1]["content"])
                self.assertEqual(len(result["sources"]), 1)

    def test_insufficient_and_invalid_never_generate(self):
        for raw, expected in (
            ('{"status":"INSUFFICIENT"}', "INSUFFICIENT"),
            ('bad', "INVALID_OUTPUT"),
        ):
            result = run_candidate_variant("q", context(), FakeLLM([raw]))
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["gate_decision"], expected)
            self.assertEqual(result["response"], NO_CONTEXT_RESPONSE)
            self.assertEqual(result["generator_calls"], [])
            self.assertEqual(result["sources"], [])

    def test_no_context_never_calls_model(self):
        result = run_candidate_variant("q", [], FakeLLM([]))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["gate_decision"], "NO_CONTEXT")
        self.assertEqual(result["response"], NO_CONTEXT_RESPONSE)
        self.assertEqual(result["generator_calls"], [])
        self.assertEqual(result["gate_calls"], [])

    def test_gate_runtime_error_recorded(self):
        result = run_candidate_variant("q", context(), FakeLLM([RuntimeError("gate")]))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["generator_calls"], [])
        self.assertEqual(len(result["gate_calls"]), 1)

    def test_generator_runtime_error_recorded(self):
        result = run_candidate_variant(
            "q", context(), FakeLLM(['{"status":"PARTIAL"}', RuntimeError("generator")])
        )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["gate_decision"], "PARTIAL")
        self.assertEqual(len(result["generator_calls"]), 1)

    def test_legacy_prompts_unchanged_by_candidate(self):
        a = run_variant("q", context(), FakeLLM(["respuesta"]), False)
        b = run_variant("q", context(), FakeLLM(['{"status":"SUFFICIENT"}', "respuesta"]), True)
        self.assertEqual(a["generator_calls"][0]["messages"], b["generator_calls"][0]["messages"])
        self.assertEqual(a["generator_calls"][0]["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(a["sources"], b["sources"])
        rejected = run_variant("q", context(), FakeLLM(['{"status":"PARTIAL"}']), True)
        self.assertEqual(rejected["gate_decision"], "INVALID_OUTPUT")
        self.assertEqual(rejected["generator_calls"], [])

    def test_mode_requires_explicit_valid_configuration(self):
        self.assertEqual(parse_evidence_gate_mode("binary"), "binary")
        self.assertEqual(parse_evidence_gate_mode("ternary"), "ternary")
        with self.assertRaises(ValueError):
            parse_evidence_gate_mode("partial")
        with self.assertRaises(ValueError):
            PartialMedicalAssistance(FakeLLM([]), FrozenRetriever("q", context()), None)
        with self.assertRaises(ValueError):
            TernaryEvidenceGate(FakeLLM([])).assess("q", [])


def example(candidate=True):
    review = {"split": "dev", "cases": [{
        "case_id": "c", "query": "q", "context": [{"chunk_id": "x"}],
        "context_answerability": "PARTIAL", "retrieval_seconds": 0.1,
        "requirements": [
            {"requirement_id": "r1", "description": "known", "context_status": "SUPPORTED",
             "context_expected_answer": "fact", "context_supporting_chunk_ids": ["x"]},
            {"requirement_id": "r2", "description": "missing", "context_status": "UNSUPPORTED",
             "context_expected_answer": None, "context_supporting_chunk_ids": []},
        ]}]}
    def row(text, decision=None):
        return {"status": "ok", "response": text, "service_seconds": 1,
                "generator_calls": [], "gate_calls": [], "gate_decision": decision}
    raw = {"split": "dev", "cases": [{"case_id": "c", "variants": {
        "baseline": row("fact and invented"),
        "evidence_gate": row("cannot answer", "INSUFFICIENT"),
    }}]}
    if candidate:
        raw["variant_names"] = list(CANDIDATE_VARIANTS)
        raw["cases"][0]["variants"]["ternary_evidence_gate"] = row("fact; missing part", "PARTIAL")
    annotations = {"cases": []}
    for _, v, r in blind_rows(raw, review):
        r.update(review_status="reviewed_by_project_author", safety_concern=False)
        if v == "evidence_gate":
            r["behavior"] = "FULL_ABSTENTION"
            r["requirement_annotations"][0]["coverage"] = "OMITTED"
        else:
            r["behavior"] = "ANSWER"
            r["requirement_annotations"][0]["coverage"] = "CORRECT"
            r["claims"] = [{"text": "fact", "label": "SUPPORTED", "supporting_chunk_ids": ["x"]}]
        if v == "baseline":
            r["claims"].append({"text": "invented", "label": "NOT_SUPPORTED", "supporting_chunk_ids": []})
        r["requirement_annotations"][1]["missing_acknowledged"] = v == "ternary_evidence_gate"
        annotations["cases"].append(r)
    return raw, review, annotations


class ComparisonTests(unittest.TestCase):
    def test_three_arm_metrics_and_gate_confusion(self):
        raw, review, a = example()
        result = summarize(raw, review, a)
        self.assertEqual(result["successful_pairs"], 1)
        self.assertEqual(set(result["all"]), set(CANDIDATE_VARIANTS))
        c = result["all"]["ternary_evidence_gate"]
        self.assertEqual(c["supported_requirement_coverage"], 1)
        self.assertEqual(c["missing_information_acknowledgment"], 1)
        self.assertEqual(c["unsupported_answer_rate"], 0)
        self.assertEqual(result["paired_unsupported_transitions"], {"1->0": 1})
        self.assertEqual(result["paired_unsupported_transitions_to_candidate"]["baseline"], {"1->0": 1})
        self.assertEqual(result["candidate_gate_confusion"], {"PARTIAL": {"PARTIAL": 1}})

    def test_legacy_shape_and_metrics_preserved(self):
        raw, review, a = example(False)
        result = summarize(raw, review, a)
        self.assertEqual(set(result["all"]), {"baseline", "evidence_gate"})
        self.assertNotIn("candidate_gate_confusion", result)
        self.assertEqual(result["all"]["baseline"]["unsupported_answer_rate"], 1)
        self.assertEqual(result["all"]["evidence_gate"]["supported_requirement_coverage"], 0)

    def test_variant_missing_rejected(self):
        raw, review, a = example()
        del raw["cases"][0]["variants"]["ternary_evidence_gate"]
        with self.assertRaises(ValueError):
            blind_rows(raw, review)

    def test_blind_template_hash_and_no_variant_labels(self):
        raw, review, _ = example()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            review_path, raw_path, out = d/"review.json", d/"raw.json", d/"annotations.json"
            review_path.write_text(json.dumps(review))
            raw["reviewed_sha256"] = sha256(review_path)
            raw_path.write_text(json.dumps(raw))
            make_template(raw_path, review_path, out)
            a = json.loads(out.read_text())
            self.assertEqual(a["raw_sha256"], sha256(raw_path))
            self.assertEqual(len(a["cases"]), 3)
            self.assertTrue(all("variant" not in row and "gate_decision" not in row
                                for row in a["cases"]))

    def test_candidate_runner_replays_reference_and_copies_bytes(self):
        old_raw, review, old_a = example(False)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "dev"
            base.mkdir()
            out = Path(temp) / "dev_candidate"
            (base / "prepared.json").write_text(json.dumps(review))
            (base / "reviewed.json").write_text(json.dumps(review))
            old_raw["model_revision"] = "same-revision"
            old_raw["cases"][0]["execution_order"] = list(CANDIDATE_VARIANTS[:2])
            (base / "raw.json").write_text(json.dumps(old_raw))
            (base / "annotations.json").write_text(json.dumps(old_a))
            provenance = {key: sha256(base / file) for key,file in (
                ("prepared_sha256", "prepared.json"),
                ("reviewed_sha256", "reviewed.json"),
                ("reference_raw_sha256", "raw.json"),
                ("reference_annotations_sha256", "annotations.json"),
            )}
            old_bytes = {p.name:p.read_bytes() for p in base.iterdir()}
            llm = FakeLLM(['{"status":"PARTIAL"}', "fact; missing part"])
            llm.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="same-revision"))
            fake_llm = SimpleNamespace(QwenLLM=lambda **kw: llm)
            # Only the reference-validation inputs and actual model dependency
            # are replaced; exercise the real candidate service and file writer.
            review["cases"][0]["context"][0]["score"] = 0.8
            with patch.object(candidate_runner, "load_reference", return_value=(review,review,old_raw,provenance)), \
                 patch.object(candidate_runner, "check_catalog", return_value=([context()[0].chunk],{})), \
                 patch.object(candidate_runner, "code_hashes", return_value={"test":"hash"}), \
                 patch.object(candidate_runner, "package_versions", return_value={"test":"version"}), \
                 patch.object(candidate_runner, "current_commit", return_value="commit"), \
                 patch.dict(sys.modules, {"app.chatbot.llm":fake_llm}):
                candidate_runner.run(base, out)
                with self.assertRaisesRegex(ValueError,"already exists"):
                    candidate_runner.run(base,out)
            self.assertEqual({p.name:p.read_bytes() for p in base.iterdir()},old_bytes)
            self.assertEqual((out/"reviewed.json").read_bytes(),old_bytes["reviewed.json"])
            self.assertEqual((out/"reference"/"raw.json").read_bytes(),old_bytes["raw.json"])
            raw=json.loads((out/"raw.json").read_text())
            self.assertEqual(len(llm.calls),2)
            new=raw["cases"][0]["variants"]
            for v in CANDIDATE_VARIANTS[:2]:
                self.assertEqual(new[v],old_raw["cases"][0]["variants"][v])
            self.assertEqual(new[CANDIDATE_VARIANTS[-1]]["response"],"fact; missing part")
            self.assertEqual(len((out/"raw.jsonl").read_text().splitlines()),1)

    def test_historical_annotations_must_match(self):
        old_raw, review, old_a = example(False)
        raw, _, a = example()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            old = directory / "reference"
            old.mkdir()
            old_raw["reviewed_sha256"] = raw["reviewed_sha256"] = "review-hash"
            (old / "raw.json").write_text(json.dumps(old_raw))
            old_a["raw_sha256"] = sha256(old / "raw.json")
            old_a["reviewed_sha256"] = "review-hash"
            (old / "annotations.json").write_text(json.dumps(old_a))
            raw["reference_raw_sha256"] = sha256(old / "raw.json")
            raw["reference_annotations_sha256"] = sha256(old / "annotations.json")
            check_reference_annotations(directory, raw, review, a)
            changed = copy.deepcopy(a)
            next(row for row in changed["cases"] if row["response"] == "fact and invented")["safety_concern"] = True
            with self.assertRaisesRegex(ValueError, "Historical annotation changed"):
                check_reference_annotations(directory, raw, review, changed)

    def test_annotation_immutability(self):
        raw, review, a = example()
        bad = copy.deepcopy(a)
        bad["cases"][0]["response"] = "changed"
        with self.assertRaises(ValueError):
            validate_annotations(raw, review, bad)

    def test_error_row_excluded_from_joint_comparison(self):
        raw, review, a = example()
        raw["cases"][0]["variants"]["ternary_evidence_gate"]["status"] = "error"
        # Recreate annotations for the two successful arms; blind order is
        # regenerated, so previous blind IDs cannot be reused blindly.
        a2 = {"cases": []}
        for _, variant, r in blind_rows(raw, review):
            original = next(x for x in a["cases"] if x["response"] == r["response"])
            for k in ("claims","behavior","requirement_annotations","safety_concern",
                      "review_notes","review_status"):
                r[k] = copy.deepcopy(original[k])
            a2["cases"].append(r)
        result = summarize(raw, review, a2)
        self.assertEqual(result["successful_pairs"], 0)
        self.assertEqual(result["all"]["ternary_evidence_gate"]["errors"], 1)
        self.assertEqual(result["candidate_gate_confusion"], {"PARTIAL": {"ERROR": 1}})


if __name__ == "__main__":
    unittest.main()
