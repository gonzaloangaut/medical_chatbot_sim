# Model backend diagnostic (post-holdout development)

The prior holdout is complete and remains a report of the earlier architecture.
Do not tune on it or rerun it as a fresh test. The seven questions in this
smoke diagnostic are curated development examples, including two known live
chat failures. They are not a representative benchmark and cannot establish
medical safety. Do not include real patient data.

The observed failures are both negative binary gate decisions on retrieved
contexts containing the required supporting passage. The relevant chunk was
second in the ranking in both cases. This does not prove that rankings or
distractors are harmless. The actual gate and ungated generator both use the
same small model. We need to separate context quality, classification and
generation, not remove RAG or indiscriminately bypass the gate.

## Run the controlled diagnostic

Stop FastAPI and other model processes first. Prepare once using real MiniLM
retrieval with the previous top-5 and 0.30 threshold, no generation model:

```bash
python -m evaluation.run_model_smoke prepare
python -u -m evaluation.run_model_smoke run --backend transformers
```

Install Ollama locally if not present using its official Linux documentation
(https://docs.ollama.com/linux). Start its local service if needed. Pull the
explicit 7B Q4_K_M model tag:

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
python -u -m evaluation.run_model_smoke run --backend ollama
```

Use the same prepared snapshot for both runs. The outputs are
`evaluation/results/model_smoke/transformers.json` and `ollama.json`, plus
journals of completed cases. Output files are never overwritten; reuse the
snapshot and choose a new `--output` if needed. If interrupted, keep the journal.
The model weights are not included in this patch. Stop the Ollama model with
`ollama stop qwen2.5:7b-instruct-q4_K_M` when done, or before loading another model.

For each retrieved context, the runner records the original binary gate
decision and an independently generated **ungated diagnostic answer**, even
if classification rejected it. This deliberately isolates model errors; it
does not override the production gate. For the two observed administration
failures, it also repeats with the single annotated relevant passage as an
oracle context (not a deployable retrieval method). A query with no accepted
context invokes neither model call. Review actual output vs retrieved evidence,
not just gate labels. The anchors refer to the KB; inspect whether the actual
context contains the needed passage before scoring. Record generation latency
and gate latency separately. Cold loading, prompt caching, runtime, quantization,
decoding implementation, and model size differ across backends; the result is a
comparison of candidate **configurations**, not a size-only ablation.

If the new model rejects both oracle contexts, inspect classifier instructions.
If it accepts oracle but rejects full context, investigate ranking/distractors.
If it still generates unsupported claims, improve the evidence-to-answer
pipeline before conversational polish. Check insufficient and partial cases, not
just whether the two administrative questions now answer.

## Optional live configuration (not default)

If the diagnostic supports proceeding, test the optional backend:
```bash
MEDICAL_LLM_BACKEND=ollama MEDICAL_LLM_MODEL=qwen2.5:7b-instruct-q4_K_M \
MEDICAL_EVIDENCE_GATE_ENABLED=1 MEDICAL_EVIDENCE_GATE_MODE=binary \
MEDICAL_LLM_DO_SAMPLE=0 python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Do not run two heavy models at once on a 16 GB laptop. The adapter uses only
the local HTTP endpoint, does not redirect through a proxy, and never loads the
historical Transformers generator when Ollama mode is selected. The original
default, RAG policy and previous evaluation runners are unchanged. No claim of
equivalent generation kernels, runtime reproducibility or performance is made.
A conversational routing layer and new behavior evaluation remain future work.
