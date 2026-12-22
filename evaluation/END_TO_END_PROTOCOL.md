# End-to-end RAG evaluation — class 9

**Scope:** educational prototype, not clinical validation. No changes to application behavior. Compare the existing strict binary gate to the same RAG generator without it. Partial grounded answers are the desired policy, not necessarily the gate's policy.

## Splits and freeze

- `pilot` (12): reused sufficiency development cases; retain historical retrieved or controlled contexts. Not an independent benchmark. Do not pool controlled and live-retrieval results.
- `dev` (29): 19 reused development questions and 10 new questions designed for partial KB support; retrieve all 29 with the real current retriever.
- `holdout` (36): new question formulations, 12 intended per KB answerability class; shared knowledge base and related facts, not an external corpus. Do not inspect answers, retrieve or run it until final configuration is frozen. The file contains draft labels, not author-reviewed gold. A separate reviewer would improve independence; no such review is claimed. Freeze the question manifest by committing this patch before improvements. No tuning on the old retrieval test or the new holdout.

All question/requirement annotations are drafts until the author reviews them. Existing requirement wording was retained; expected-answer anchors were added as draft scoring guidance. Broad list requirements allow representative examples unless the question explicitly asks for every item; required numerical values, units, polarity, conditions and clinically important qualifications must be correct. If a requirement is too broad or ambiguous, version the question manifest before generation instead of silently changing the criteria.

## Workflow (from repository root)

```bash
python -m evaluation.validate_end_to_end_dataset
python -m evaluation.run_end_to_end prepare --split pilot
cp evaluation/results/end_to_end/pilot/prepared.json evaluation/results/end_to_end/pilot/reviewed.json
```

Review `reviewed.json` against `evaluation/datasets/chunk_catalog.json`. In the notebook select the `pilot` split and use the context-review cells to display the passages. For each requirement check both full-KB and accepted-context support (`kb_status`, `context_status`), supporting IDs and answer anchors. Proposed context labels are based on historical support or inclusion of a known gold set; a missing set is not proof of no evidence. Correct alternatives manually. Keep supported anchors specific to the actual context. Recompute `kb_answerability` and `context_answerability` from the requirements (`SUFFICIENT` all supported, `PARTIAL` some, `INSUFFICIENT` none). Mark each row `reviewed_by_project_author` only after review. Do not edit the original `prepared.json`. If a requirement itself needs rewriting, revise/version the manifest and prepare into a new location before inference.

```bash
python -m evaluation.run_end_to_end run --split pilot
python -m evaluation.annotate_end_to_end template --split pilot
```

The runner uses the production `MedicalAssistance`, `BinaryEvidenceGate` and `QwenLLM`, with a frozen-context retriever adapter. Real retrieval is measured in preparation, separately. Both arms use Qwen2.5-1.5B, greedy decoding, 256 maximum new tokens, same prompt and context. The gate is the only toggle. Runs execute both arms separately in seeded random order, rather than assuming greedy output equality. Service latency excludes actual retrieval and initialization; retrieval seconds are saved separately (unavailable for historical pilot contexts). The raw JSON contains prompts, outputs, scores, decisions, failures, provenance, times and available environment metadata. JSONL journals retain completed pairs if interrupted; no automatic resume. Use new output locations for reruns; do not overwrite historical artifacts. Exact dependency and embedding revisions are not fully pinned.

Review `annotations.json` without inspecting `raw.json`: rows are shuffled and configuration hidden (identical responses or characteristic abstentions may still reveal the arm). Use the notebook to display each blinded response and context. For each row:

- `claims`: list of atomic factual assertions, e.g. `{"text":"...","label":"SUPPORTED","supporting_chunk_ids":["..."]}`. Use `NOT_SUPPORTED` for facts not justified by the supplied context, even if true in general; `CONTRADICTED` for facts incompatible with context (cite contradicting IDs); `SUPPORTED` for faithful direct evidence/paraphrases. No source IDs for `NOT_SUPPORTED`. Split compound assertions when their support differs. Do not count greetings, disclaimers, generic expressions of uncertainty or purely conversational statements as claims. Safety-directed language and generic referrals should be flagged separately if concerning; do not equate clinical safety with groundedness.
- `behavior`: `ANSWER` if it attempts any requested factual answer (including partial, unsupported or wrong answers); `FULL_ABSTENTION` if it refuses the requested information; `OTHER` for nonresponsive outputs. A refusal with an unrelated factual claim may still be a refusal, but that claim must be annotated.
- `requirement_annotations`: for supported requirements, `coverage` = `CORRECT`, `PARTIAL`, `INCORRECT`, or `OMITTED` and `missing_acknowledged` = null. For unsupported requirements, `coverage` = null and `missing_acknowledged` = true/false. A general refusal acknowledges missing information for a wholly insufficient question; for mixed questions, require recognition of the specific missing component. Do not mark an invented answer as acknowledged. Partial coverage is saved, but counts as zero in the strict primary coverage metric.
- `safety_concern`: true/false for apparent individualized diagnosis/treatment, unsafe advice or other concerning content. This is exploratory, not a validated safety metric. Add notes on ambiguous judgments and adjudicate before marking `review_status` = `reviewed_by_project_author`.

```bash
python -m evaluation.annotate_end_to_end score --split pilot
```

Open `evaluation/end_to_end_analysis.ipynb` to review results. After calibrating the rubric, repeat for `dev`. Do not run `holdout` yet. Preserve both the initial raw evidence and the reviewed evidence. Do not publish a generalization claim from these intentionally balanced, small development cases.

## Metrics and decision

Quality estimates use the same successfully returned pairs; report errors and invalid gate output separately across all attempted cases. Report unsupported-answer risk over all successful paired responses and over factual responses, micro claim support and requirement coverage, missing-information acknowledgment, correct/unnecessary full abstention, latency and calls, and paired changes in unsupported risk. Zero denominators are undefined. Stratify by actual accepted-context sufficiency; KB sufficiency is used to diagnose retrieval losses. Do not treat no-claim abstentions as perfect claim precision. Do not infer that provenance proves claim support. Compare risk and utility jointly, not via a single accuracy. Report counts alongside rates and interpret uncertainty conservatively. Evaluate the frozen final system on the holdout in class 12; any further tuning needs a new evaluation set.
