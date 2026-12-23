FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/chatbot/.cache/huggingface

# Keep the CPU embedding model in this container. Ollama runs on the host.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 chatbot \
    && mkdir -p "$HF_HOME" \
    && chown -R chatbot:chatbot /home/chatbot

# Do not copy experiment outputs, local secrets, git history or virtualenvs.
COPY app/ app/
COPY data/knowledge/ data/knowledge/

USER chatbot
EXPOSE 8000

# Standalone CPU fallback retains the previous default backend.
# Compose overrides the command to bind to loopback for host networking.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
