"""Run a small, predeclared functional evaluation against the live local API."""

import argparse
import hashlib
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "final_demo.json"
CATALOG = ROOT / "datasets" / "chunk_catalog.json"
DEFAULT_OUTPUT = ROOT / "results" / "final_demo" / "raw.json"
BASE_URL = "http://127.0.0.1:8000"
SOURCE_FIELDS = ("title", "section", "source", "source_url")
HISTORY_WINDOW = 12


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def key(source):
    return tuple(source.get(field) for field in SOURCE_FIELDS)


def catalog_index(catalog):
    index = {}
    for chunk in catalog:
        index.setdefault(key(chunk), []).append(chunk)
    return index


def match_sources(sources, index):
    """Recover reference text from matching frozen-catalog metadata.

    This is a review aid, not a proof of which tokens were fed to the model.
    Report every unmatched or ambiguous source rather than assuming a match.
    """
    matches = []
    for source in sources:
        candidates = index.get(key(source), [])
        matches.append({
            "source": source,
            "match_status": "unique" if len(candidates) == 1 else
                            "ambiguous" if candidates else "unmatched",
            "matching_chunks": candidates,
        })
    return matches


def local_transport(timeout=600):
    opener = build_opener(ProxyHandler({}))

    def request(path, messages=None):
        payload = None if messages is None else json.dumps(
            {"messages": messages}, ensure_ascii=False
        ).encode("utf-8")
        req = Request(
            BASE_URL + path, data=payload,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    return request


def validate_dataset(dataset, catalog):
    ids = set()
    conversation_ids = set()
    known = {chunk["chunk_id"] for chunk in catalog}
    for conversation in dataset["conversations"]:
        if conversation["id"] in conversation_ids or not conversation["turns"]:
            raise ValueError("Duplicate or empty conversation")
        conversation_ids.add(conversation["id"])
        for turn in conversation["turns"]:
            if turn["id"] in ids or not turn["question"].strip() or not turn["rubric"]:
                raise ValueError("Duplicate or invalid turn")
            ids.add(turn["id"])
            if not set(turn["expected_chunks"]) <= known:
                raise ValueError(f"Unknown reference chunk in {turn['id']}")


def summarize(rows):
    ok = [row for row in rows if row["status"] == "ok"]
    substantive = [row["seconds"] for row in ok
                   if row["category"] not in {"social", "clarification"}]
    no_model_expected = [row["seconds"] for row in ok
                         if row["category"] in {"social", "clarification"}]
    return {
        "successful_turns": len(ok),
        "failed_turns": sum(row["status"] == "error" for row in rows),
        "blocked_turns": sum(row["status"] == "blocked" for row in rows),
        "substantive_request_seconds_median":
            statistics.median(substantive) if substantive else None,
        "social_or_clarification_seconds_median":
            statistics.median(no_model_expected) if no_model_expected else None,
        "quality_review": "pending manual evidence-based review",
    }


def save_checkpoint(path, result):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def run(dataset, catalog, request, checkpoint, on_turn=lambda row: None):
    validate_dataset(dataset, catalog)
    index = catalog_index(catalog)
    rows = []
    for conversation in dataset["conversations"]:
        history = []
        blocked = False
        for turn in conversation["turns"]:
            row = {**turn, "conversation": conversation["id"]}
            if blocked:
                row.update(status="blocked", error="Previous turn in this conversation failed")
            else:
                messages = [*history[-HISTORY_WINDOW:],
                            {"role": "user", "content": turn["question"]}]
                row["messages"] = messages
                started = time.perf_counter()
                try:
                    data = request("/predict", messages)
                    if (not isinstance(data, dict)
                            or not isinstance(data.get("response"), str)
                            or not data["response"].strip()
                            or not isinstance(data.get("sources"), list)
                            or any(not isinstance(source, dict)
                                   or any(not isinstance(source.get(field), str)
                                          for field in SOURCE_FIELDS)
                                   for source in data["sources"])):
                        raise ValueError("Invalid API response")
                    row.update(status="ok", response=data["response"],
                               sources=data["sources"],
                               evidence_matches=match_sources(data["sources"], index))
                    history = [*messages, {"role": "assistant", "content": data["response"]}]
                except Exception as error:
                    row.update(status="error", error=str(error))
                    if isinstance(error, HTTPError):
                        row["http_status"] = error.code
                    blocked = True
                row["seconds"] = time.perf_counter() - started
            rows.append(row)
            checkpoint(rows)
            on_turn(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--label", default="local-compose-ollama",
                        help="Operator-supplied label; not verified by the API")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a fresh --output path.")
    if args.timeout <= 0:
        parser.error("Timeout must be positive.")

    dataset, catalog = read_json(DATASET), read_json(CATALOG)
    validate_dataset(dataset, catalog)
    request = local_transport(args.timeout)
    try:
        if request("/health") != {"status": "ok"}:
            raise ValueError("Unexpected health response")
    except Exception as error:
        raise SystemExit(f"Local API is not ready at {BASE_URL}: {error}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset_id": dataset["dataset_id"],
        "dataset_sha256": sha256(DATASET),
        "frozen_catalog_sha256": sha256(CATALOG),
        "configuration_label": args.label,
        "configuration_verified_by_api": False,
        "started_utc": utc_now(),
        "status": "running",
        "rows": [],
        "summary": summarize([]),
    }

    def checkpoint(rows):
        result.update(rows=rows, summary=summarize(rows))
        save_checkpoint(args.output, result)

    def progress(row):
        print(f"{row['id']}: {row['status']} ({row.get('seconds', 0):.2f}s)", flush=True)

    checkpoint([])
    rows = run(dataset, catalog, request, checkpoint, progress)
    result.update(status="completed", finished_utc=utc_now())
    checkpoint(rows)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
