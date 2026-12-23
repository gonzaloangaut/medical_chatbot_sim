"""Tests for the final local-API smoke runner (no real model requests)."""
import tempfile
import unittest
from pathlib import Path

from evaluation.run_final_demo import (
    DATASET, CATALOG, catalog_index, match_sources, read_json, run,
    save_checkpoint, summarize, validate_dataset,
)


def turn(identifier):
    return {
        "id": identifier, "category": "followup", "question": "?",
        "expected_chunks": [], "rubric": "Review",
    }


def fixture():
    return {"conversations": [
        {"id": "a", "turns": [turn("a1"), turn("a2")]},
        {"id": "b", "turns": [turn("b1")]},
    ]}


class FinalDemoTests(unittest.TestCase):
    def test_dataset_is_valid(self):
        dataset = read_json(DATASET)
        validate_dataset(dataset, read_json(CATALOG))
        self.assertEqual(sum(len(c["turns"]) for c in dataset["conversations"]), 18)

    def test_history_and_checkpoints(self):
        calls, checkpoints = [], []

        def request(path, messages):
            calls.append((path, messages))
            return {"response": "FAKE", "sources": []}

        rows = run(fixture(), [], request, lambda rows: checkpoints.append(len(rows)))
        self.assertEqual([len(messages) for _, messages in calls], [1, 3, 1])
        self.assertEqual(calls[1][1][1], {"role": "assistant", "content": "FAKE"})
        self.assertEqual(checkpoints, [1, 2, 3])
        self.assertEqual(summarize(rows)["successful_turns"], 3)

    def test_invalid_response_blocks_only_current_conversation(self):
        calls = []

        def request(path, messages):
            calls.append(messages)
            if len(calls) == 1:
                return {"response": "INVALID", "sources": "not-a-list"}
            return {"response": "FAKE", "sources": []}

        rows = run(fixture(), [], request, lambda rows: None)
        self.assertEqual([r["status"] for r in rows], ["error", "blocked", "ok"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(summarize(rows)["blocked_turns"], 1)

    def test_exact_metadata_match_and_ambiguity(self):
        source = {"title": "T", "section": "S", "source": "SRC", "source_url": "urn:test"}
        chunk = {**source, "chunk_id": "c", "content": "Evidence"}
        self.assertEqual(match_sources([source], catalog_index([chunk]))[0]["match_status"], "unique")
        self.assertEqual(match_sources([source], catalog_index([chunk, chunk]))[0]["match_status"], "ambiguous")
        self.assertEqual(match_sources([source], catalog_index([]))[0]["match_status"], "unmatched")

    def test_checkpoint_replaces_complete_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            save_checkpoint(path, {"status": "running"})
            save_checkpoint(path, {"status": "completed"})
            self.assertEqual(read_json(path), {"status": "completed"})
            self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
