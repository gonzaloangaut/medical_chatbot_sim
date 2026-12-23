# Local conversational demo

Educational/portfolio prototype. **Not clinically validated; no real patient
records, emergency triage, diagnoses, treatment decisions or personal medical
data.** Demo Health Clinic is fictional.

## Native mode (recommended for development)

Requirements: Python 3.12 in a virtual environment and Ollama running locally.
Install the CPU runtime and pull the local quantized model:

```bash
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama list

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in a browser. Swagger remains at /docs; /health
checks the API process, not Ollama availability. The existing terminal client
also works.

The browser sends the last 12 prior messages and the new question to /predict.
The service uses a recent previous user topic only for recognized follow-ups,
not as evidence. History lives in the browser page, does not persist across
reloads, and can be cleared using Nueva conversación. Sources are the retrieved
passages given to the model, not verified citations. The displayed time is
client-observed request latency (retrieval + generation + API overhead);
greetings return locally without model inference.

## Docker Compose with host Ollama (Linux Docker Engine)

This mode intentionally shares the host network so a container can reach
the existing Ollama service on `127.0.0.1:11434`. No model is copied,
no Ollama port is published, and no NVIDIA container runtime is needed.
GPU/CPU model placement is handled by host Ollama, while embeddings use CPU.

Host networking is less isolated than a bridge network: use this only as a
trusted local demo on Linux, not a public deployment or production security
configuration. FastAPI binds to localhost. Do not change the bind address or
make Ollama public. No port mapping is required. Docker Desktop and rootless
network behavior may differ; this recipe targets native Linux Docker Engine.

Use Docker without sudo if your account is configured for it.

1. Confirm host prerequisites:

   ```bash
   docker compose version
   curl -fsS http://127.0.0.1:11434/api/version
   ollama list
   ```

2. Stop any native Uvicorn instance (Ctrl+C) to release port 8000.
3. Build and start:

   ```bash
   sudo docker compose config
   sudo docker compose up --build
   ```

   The first build downloads Python dependencies and the first startup fetches
   the MiniLM embedding model if it is not cached. A named volume retains the
   Hugging Face cache. No language-model files are copied into the image.

4. In a separate terminal:

   ```bash
   curl -fsS http://127.0.0.1:8000/health
   curl -fsS -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"¿Cómo solicito mi historia clínica en Demo Health Clinic?"}]}' \
     http://127.0.0.1:8000/predict
   ollama ps
   ```

   Open http://127.0.0.1:8000 and test a full conversation, including
   “¿Y cuánto demora?”, “Nueva conversación” and the expandable sources.

5. Stop the service with Ctrl+C, followed by `sudo docker compose down`.
   Do not add `-v` unless you want to delete the downloaded embedding cache.
   Host Ollama and its models are unaffected.

### Troubleshooting

- Port 8000 in use: stop the native uvicorn process.
- Startup downloads: watch the Compose logs; the embedding model requires a
  network connection on first startup.
- Hello works but a substantive question returns an error: check
  `curl -fsS http://127.0.0.1:11434/api/version` and `ollama list` on the host.
  A healthy API process does not guarantee the model is available.
- After a successful substantive question, check `ollama ps` promptly; the
  adapter's keep-alive is two minutes. Model placement and speeds depend on
  available VRAM/RAM. Do not run an extra Transformers language model
  alongside Ollama on memory-constrained systems.

The maintained Docker image uses the local Ollama path only. The previous
Transformers generator and experimental gate are available in the archive tag.
