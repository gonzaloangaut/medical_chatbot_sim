# Medical Chatbot Simulation

An educational, local medical-information chatbot with a Spanish conversational
interface, FastAPI, multilingual retrieval-augmented generation (RAG), and
quantized Qwen2.5 running through Ollama.

**Educational/portfolio prototype only.** Not clinically validated or intended
for diagnosis, prescribing, emergency triage, treatment decisions, or real
patient data. Demo Health Clinic and its policies are fictional.

## Run the local demo

### Docker Compose (native Linux Docker Engine)

Install Ollama on the host, start its local service, and download the model:

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
curl -fsS http://127.0.0.1:11434/api/version
sudo docker compose up --build
```

Open **http://127.0.0.1:8000**. Swagger API documentation is at
http://127.0.0.1:8000/docs. Stop the stack with Ctrl+C and
`sudo docker compose down` (without `-v` to retain the embedding cache).
Use Docker without sudo if your account is configured for it.

Ollama runs on the host and manages CPU/GPU placement. Only the API and CPU
embedding model run inside the container. The first build/startup downloads
dependencies and the embedding model. Compose uses host networking to reach
local Ollama; this is a trusted localhost demo, not a public deployment.
See [local setup and troubleshooting](docs/LOCAL_DEMO.md).

### Native Python (development)

With Python 3.12, a virtual environment and the same running host Ollama:

```bash
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, `python chat_test.py` opens the CLI client. Run
`python -m pytest -q` for the retained automated tests. Model downloads are
not required by the mocked service and API tests.

The default generation model is `qwen2.5:7b-instruct-q4_K_M`. The adapter
also allows the explicit local `qwen2.5:3b-instruct-q4_K_M` tag through
`MEDICAL_LLM_MODEL` for lower-memory devices; that alternative was not the
final evaluated configuration. Runtime dependencies are pinned to the direct
versions observed in the working container, including the CPU torch wheel
and Transformers dependency of SentenceTransformers. This is not a complete
transitive dependency/model-artifact lock.

## Architecture

```text
Startup: English Markdown (15 documents)
         -> loader -> section chunks (54)
         -> multilingual MiniLM -> in-memory embedding index

Request: browser or CLI -> POST /predict -> conversation routing
          |-- greeting / thanks / clarification -> fixed response
          +-- independent question or topic-expanded follow-up
              -> cosine retrieval (top 5, best score >= 0.30)
                  |-- no context -> fixed abstention
                  +-- retrieved passages -> grounded prompt
                      -> Ollama (Qwen2.5 7B, local) -> answer
                      -> API response + retrieved source metadata
```

- **Knowledge:** 12 general medical-information documents adapted from
  MedlinePlus and three fictional clinic-policy documents. Markdown front
  matter and section titles preserve provenance.
- **Retrieval:** pretrained
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` on CPU;
  embeds title, section and contents. Spanish queries can retrieve English
  passages. No fine-tuning or external vector database is needed.
- **Conversation:** deterministic social replies and recognized short
  follow-ups. The prior independent user topic helps formulate the retrieval
  query, but is not evidence. No durable memory or patient-record access.
- **Generation:** a single local model call, temperature 0, 4096-token
  context and up to 256 generated tokens. No LLM evidence classifier or
  remote-model fallback. The similarity threshold is a relevance filter,
  not a calibrated confidence or sufficiency measure.
- **Sources:** the returned list is the metadata of retrieved passages passed
  into the prompt, not verified citations for individual claims.

## Code map

| Path | Responsibility |
|---|---|
| `app/main.py` | Assemble the knowledge base, retriever, LLM and API |
| `app/chatbot/knowledge.py` | Load structured Markdown |
| `app/chatbot/chunking.py` | Split documents into section chunks |
| `app/chatbot/models.py` | Internal data structures |
| `app/chatbot/retrieval.py` | Encode and rank evidence |
| `app/chatbot/conversation.py` | Detect social turns and recover recent topics |
| `app/chatbot/service.py` | Coordinate RAG, prompt and response |
| `app/chatbot/ollama_llm.py` | Local Ollama HTTP adapter |
| `app/schemas.py`, `app/api.py` | Validate JSON and expose HTTP routes |
| `app/web/`, `chat_test.py` | Browser and terminal clients |
| `Dockerfile`, `compose.yaml` | Local deployment |
| `tests/`, `evaluation/` | Automated tests and final demo review |

## API

`GET /health` checks the API process, not model availability.
`POST /predict` accepts a list of up to 13 messages (12 previous messages
and the newest user turn), with nonblank content of up to 8000 characters
each and roles `user` or `assistant`. The last message must be a user
message. History is supplied by the client, not stored by the backend.

```bash
curl -fsS -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"¿Cómo solicito mi historia clínica en Demo Health Clinic?"}]}' \
  http://127.0.0.1:8000/predict
```

The response contains `response` (Spanish text) and `sources` (a list of
objects with title, section, source and source_url). Social and no-context
responses have an empty source list. An unavailable generator returns HTTP
503; invalid request bodies return HTTP 422.

## Evaluation and limitations

The local demo used 18 turns across 10 conversations. We retained the original
run and performed a targeted system-prompt refinement after reviewing its
failures.

| Metric | Original | Refined |
|---|---:|---:|
| Successful API turns | 18/18 | 18/18 |
| Pass / partial / fail (manual review) | 12 / 3 / 3 | 15 / 2 / 1 |
| Complete expected evidence sets retrieved | 12/12 | 12/12 |
| Unique source metadata matches | 65/65 | 65/65 |
| Median substantive request latency | 7.65 s | 8.20 s |
| Median source-bearing request latency | 9.86 s | 9.84 s |

The two runs retrieved identical ordered source lists and matching catalog
passages for every turn. We retained the refined prompt, which improves
several known failure cases without an additional generation call. These are
descriptive results from a small, reused acceptance checklist, not an
independent holdout, clinical validation or controlled speed comparison.

Read the [original manual review](evaluation/results/final_demo/review.md)
and [raw output](evaluation/results/final_demo/raw.json), the
[refinement comparison](evaluation/results/final_demo/refinement_review.md)
and [refined raw output](evaluation/results/final_demo/raw_refinement.json),
and the [rerun protocol](evaluation/FINAL_DEMO_PROTOCOL.md).

Important limitations remain: unsupported details, translation errors,
imperfect topic recovery, tangential sources and omission of urgency in a
warning-sign example. No clinical safety is established. Do not submit
sensitive data or rely on the chatbot for medical decisions.

## Experimental history

The branch now focuses on the final conversational application. Earlier
retrieval benchmarks, generation experiments, binary/ternary evidence gates,
model comparisons, notebooks, tests and full outputs are retained in
[archive-experiments-v1](https://github.com/gonzaloangaut/medical_chatbot_sim/tree/archive-experiments-v1).
See [experimental findings and design decisions](docs/EXPERIMENTS.md).
