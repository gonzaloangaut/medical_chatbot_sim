# Partial-evidence candidate — class 10

Educational simulation only. The previous end-to-end development evaluation showed
that a strict binary gate prevented unsupported answers on wholly insufficient
questions, but rejected supported portions of mixed questions. It did not make
the answers it allowed consistently grounded.

## Candidate

Keep the historical baseline and binary policies unchanged. The new experimental
policy combines:

- Ternary evidence classification (SUFFICIENT, PARTIAL, INSUFFICIENT), based
  on whether every, some, or none of the requested components has direct support.
- Route SUFFICIENT and PARTIAL to the answer generator. Refuse INSUFFICIENT,
  empty retrieval and invalid gate JSON without generating an answer.
- A focused generator prompt: answer each supported part, explicitly identify
  unavailable parts, avoid extra factual claims and preserve important
  qualifications. The evaluator is not a factual verifier, and both LLM calls
  may still make mistakes.

These two changes form **one combined candidate**, not a one-factor ablation.
Do not attribute any observed improvement solely to the ternary classification.
The application remains unchanged by default. Ternary mode is opt-in only:

```bash
MEDICAL_EVIDENCE_GATE_ENABLED=1 MEDICAL_EVIDENCE_GATE_MODE=ternary \
  MEDICAL_LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct MEDICAL_LLM_DO_SAMPLE=0 \
  uvicorn app.main:app
```

The existing binary flag still works unchanged. Do not enable the candidate by
default before evaluating it.

## Development comparison

From the repository root, keep the original `evaluation/results/end_to_end/dev/`
prepared, reviewed, raw and signed annotation files. The runner validates their
hashes and configuration and replays exactly the same context passages. With the
same model, decoding, Python and package versions, it generates **only** the third
arm and copies the original two arms verbatim. The candidate's run directory is
new; the historical directory is never overwritten. If interrupted, preserve the
partial journal rather than deleting the reference run. There is no automatic
resume in this version.

```bash
python -m unittest discover -s tests -p test_partial_evidence.py
python -m pytest -q
python -u -m evaluation.run_partial_candidate
python -m evaluation.annotate_end_to_end template --split dev \
  --run-dir evaluation/results/end_to_end/dev_candidate
```

Review the shuffled template without inspecting the raw variant mapping. The
previous two arms' factual claims, requirement labels, behavior and safety flags
must be reused **unchanged**. Match prior reviewed rows by case ID, exact question,
retrieved IDs, requirements and response; identical outputs must have identical
quality labels. Review genuinely new responses using the same rubric as in
`END_TO_END_PROTOCOL.md`. The new template contains all successful responses
(87 if all 29 cases complete in all arms). The historical annotations are also
verified by the scorer. Reuse introduces imperfect blinding, since the reviewer
may recognize historical responses. Explicit author sign-off is still required.

```bash
python -m evaluation.annotate_end_to_end score --split dev \
  --run-dir evaluation/results/end_to_end/dev_candidate
```

The reported primary comparison uses cases with a successful result in all
three arms; errors and invalid gate decisions are counted on all attempted
cases. The old latency observations are historical (not collected in a single
three-arm randomized run). They are descriptive comparisons only. A retrieval
empty refusal is counted separately from an actual model gate decision.
The scorer also reports the candidate gate confusion by reviewed context
answerability and paired unsupported-answer transitions versus each prior arm.

## Development decision (before candidate results)

Prioritize retaining correct abstention on wholly insufficient context and
reducing the rate of unnecessary abstention on sufficient or partial context.
Compare groundedness and supported-requirement coverage jointly; do not accept
a lower raw unsupported-answer rate obtained only by refusing everything. Check
explicit recognition of missing components and conditional unsupported-answer
rate among factual outputs. Inspect safety flags individually; no clinical
validation is claimed. If needed, iterate only against development data and
preserve earlier runs. Once a configuration is chosen, freeze it before a
separate holdout experiment. Do not inspect or run holdout in this stage.
