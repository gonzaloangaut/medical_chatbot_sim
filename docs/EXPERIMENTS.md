# Experiments and decisions

The permanent Git tag
[`archive-experiments-v1`](https://github.com/gonzaloangaut/medical_chatbot_sim/tree/archive-experiments-v1)
points to the pre-cleanup application and complete experimental history
(commit `ba1717b`). Browse the tag to inspect original protocols, datasets,
notebooks, scripts, annotations, outputs and tests. They are archived because
they refer to earlier application interfaces, not because their results were
discarded. They should not be run as if they evaluated the final 7B system.

## Retrieval

The 120-query retrieval benchmark separated development and held-out test
queries. With the selected MiniLM, top-five retrieval and top-one threshold
of 0.30, the historical answerable test subset had Recall@5 of 95.56% and
complete-evidence@5 of 93.33%. Good retrieval does not ensure sufficient
evidence or a grounded answer. The final application retained this retrieval
configuration rather than introducing another ranking model.

## Evidence classifiers

The project investigated whether a separate model-generated evidence gate
could identify answerable questions before generation. It explored binary
sufficiency and a ternary sufficient/partial/insufficient decision, including
counterfactual contexts and partial-answer workflows.

The 36-case held-out end-to-end comparison of the earlier baseline and binary
gate found:

| Metric | Baseline | Evidence gate |
|---|---:|---:|
| Answers containing unsupported claims | 52.8% | 30.6% |
| Correct abstention on insufficient evidence | 75.0% | 100.0% |
| Coverage of supported requirements | 71.4% | 50.0% |
| Unnecessary abstention | 0.0% | 37.5% |
| Unsupported answers among factual answers | 65.5% | 73.3% |

The additional gate reduced overall unsupported-answer frequency partly by
refusing more questions. It did not establish stronger grounding conditional
on factual answers, and substantially reduced coverage. Partial-evidence
experiments did not establish a reliable alternative. These results refer
only to the older evaluated configuration, not the final Qwen2.5 7B system.
The final design therefore does not include an LLM evidence gate. It retains
the retrieval acceptance threshold and grounding instructions.

## Model and conversation changes

Early experiments used Qwen2.5 0.5B and 1.5B through Transformers.
The final demo moved to quantized Qwen2.5 7B through local Ollama, avoiding
a second inference for classification. On the development laptop with a
4 GB RTX 2050, Ollama reported 20% CPU / 80% GPU model placement for the
loaded model. That observation is not a reproducible acceleration benchmark
or a guarantee of placement on another machine.

Conversation routing recognizes common Spanish greetings and short follow-ups,
reusing an independent user topic only when a follow-up is recognized.
The API returns retrieved evidence metadata rather than asking the LLM to
create citations. Final web and CLI clients supply bounded history with each
request. Neither model is fine-tuned in this project.

## Final assessment

See [the original review](../evaluation/results/final_demo/review.md) and
[the prompt-refinement regression review](../evaluation/results/final_demo/refinement_review.md).
A targeted prompt adjustment improved the manual verdicts on the reused
checklist from 12 pass / 3 partial / 3 fail to 15 pass / 2 partial / 1 fail.
The remaining failure omitted warning-sign urgency. No additional LLM call
or retriever change was introduced. The reused checklist cannot establish
independent performance gains.
The historical tests and evaluation results remain available through the tag,
but the maintained application has a single generation path and a smaller
test/evaluation surface. No clinical safety, production readiness, or
statistical superiority claim follows from the comparisons.
