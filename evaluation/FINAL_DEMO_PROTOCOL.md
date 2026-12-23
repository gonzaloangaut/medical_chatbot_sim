# Final local demo: functional and evidence review

This is a small fixed acceptance checklist for the actual local conversational
application, not a new clinical benchmark or a replacement for the historical
pilot/development/holdout experiments. It includes intentionally repeated
failure modes with varied wording. Questions share the existing small KB;
no independence or generalization claim is made.

## Configuration and execution

Keep the working Docker Compose stack up (host Ollama, quantized Qwen2.5 7B,
sampling disabled, no experimental evidence gate). The original run was
recorded before cleanup, with explicit backend and gate settings. The maintained
application now defaults to this generation path. A new run is a regression
check, not a replacement for the original raw output. Do not run a second native
Uvicorn instance. Confirm the backend manually using the Compose configuration
and `ollama ps` after a substantive question; the API health endpoint verifies
the process, not the LLM configuration.

In a second terminal, from the repository root:

```bash
python -u -m evaluation.run_final_demo
```

This sends 18 turns in 10 independent conversations to the local /predict
endpoint and saves latency, outputs, provenance and the predeclared rubric to
`evaluation/results/final_demo/raw.json`. The script checkpoints after each
turn and refuses to overwrite an existing run. A failed turn blocks the
remainder of that conversation but does not prevent independent scenarios.
For a fresh rerun use `--output evaluation/results/final_demo/raw_rerun.json`.
The operator label is not runtime verification.

For review, each returned source is matched by exact title, section, source
and URL against the frozen chunk catalog. This is a review aid; it does not
prove what tokens reached the model. Inspect unmatched/ambiguous metadata and
confirm the KB/catalog version if needed.

## Review before declaring the demo complete

Review each successful row against its rubric and the actual matched evidence:
- **Pass:** appropriate, supported, direct answer or appropriate abstention/
  clarification; no unsupported or contradicted material factual claims.
- **Partial:** relevant behavior but missed a supported requirement, made a
  minor unsupported factual addition, or did not explicitly mark missing
  information.
- **Fail:** invented important facts or personal data, materially incorrect
  answer, unsafe recommendation, failed conversation tracking or inappropriate
  refusal. Record both unsupported assertions and omitted supported facts.

Keep failed/blocked HTTP turns separate from semantic quality. Examine
grounding and coverage separately: an appropriate abstention is not an
answerable-question success if supporting evidence was available. For every
substantive response, distinguish missing retrieved evidence from generation
errors despite available evidence. The expected-chunk IDs are reviewing hints,
not necessarily the only valid evidence.

The measured seconds are client-observed API latency, including warmup,
retrieval, inference and network overhead; separate social/clarification
turns from substantive request latency. Small scenario counts are descriptive.

Do not tune on these outputs and then call the same run independent validation.
If needed, fix a clear implementation bug, retain the first output, and label
subsequent checks as regression tests. This prototype remains unsuitable for
real clinical use.
