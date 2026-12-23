"use strict";

const messages = document.querySelector("#messages");
const form = document.querySelector("#chat-form");
const input = document.querySelector("#question");
const send = document.querySelector("#send");
const reset = document.querySelector("#reset");
const connection = document.querySelector("#connection");
const status = document.querySelector("#request-status");
const suggestions = [...document.querySelectorAll(".suggestion")];

// Keep the conversation in page memory, not localStorage or the server.
const history = [];
const HISTORY_WINDOW = 12;
let pending = false;

function element(tag, className, text) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (text !== undefined) result.textContent = text;
  return result;
}

function safeSourceURL(value) {
  try {
    const parsed = new URL(value);
    return ["https:", "http:"].includes(parsed.protocol) ? parsed.href : null;
  } catch {
    return null;
  }
}

function renderSources(sources) {
  const details = element("details", "sources");
  details.append(element("summary", "", `Fuentes recuperadas (${sources.length})`));
  details.append(element("p", "source-note",
    "Documentos usados como contexto, no citas verificadas de cada afirmación."));
  const list = element("ul", "source-list");
  for (const source of sources) {
    const item = element("li");
    item.append(element("div", "source-title", source.title));
    item.append(element("span", "source-section", source.section));
    item.append(element("span", "source-meta", source.source));
    const url = safeSourceURL(source.source_url);
    if (url) {
      const link = element("a", "source-link", "Abrir fuente ↗");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      item.append(link);
    } else if (String(source.source_url).startsWith("urn:medical-chatbot-sim:")) {
      item.append(element("span", "source-meta", "Documento de la clínica ficticia"));
    }
    list.append(item);
  }
  details.append(list);
  return details;
}

function appendMessage(role, text, sources = []) {
  const row = element("article", `message ${role}`);
  if (role === "assistant") {
    const icon = element("span", "bot-icon", "+");
    icon.setAttribute("aria-hidden", "true");
    row.append(icon);
  }
  const main = element("div", "message-main");
  main.append(element("div", "message-label", role === "user" ? "Vos" : "Asistente"));
  // Model and user text are data. Never render them with innerHTML.
  main.append(element("div", "bubble", text));
  if (sources.length) main.append(renderSources(sources));
  row.append(main);
  messages.append(row);
  messages.scrollTop = messages.scrollHeight;
  return row;
}

function setStatus(text = "", error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function setPending(value) {
  pending = value;
  send.disabled = value;
  input.disabled = value;
  reset.disabled = value;
  suggestions.forEach(button => { button.disabled = value; });
  messages.setAttribute("aria-busy", String(value));
}

function resetConversation() {
  if (pending) return;
  history.length = 0;
  messages.replaceChildren();
  input.value = "";
  setStatus();
  appendMessage("assistant", "¡Hola! Soy un asistente de información médica general y de trámites de Demo Health Clinic. ¿En qué te puedo ayudar?");
  input.focus();
}

async function checkHealth() {
  try {
    const response = await fetch("/health", {cache: "no-store"});
    if (!response.ok || (await response.json()).status !== "ok") throw new Error("API");
    connection.textContent = "API conectada";
    connection.className = "connection online";
  } catch {
    connection.textContent = "API no disponible";
    connection.className = "connection offline";
  }
}

async function submitQuestion() {
  const question = input.value.trim();
  if (!question || pending) return;
  const userTurn = {role: "user", content: question};
  const row = appendMessage("user", question);
  setPending(true);
  setStatus("Buscando información y generando una respuesta…");
  const started = performance.now();
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({messages: [...history.slice(-HISTORY_WINDOW), userTurn]})
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (typeof data.response !== "string" || !Array.isArray(data.sources)) {
      throw new Error("Invalid response");
    }
    appendMessage("assistant", data.response, data.sources);
    history.push(userTurn, {role: "assistant", content: data.response});
    if (history.length > HISTORY_WINDOW) history.splice(0, history.length - HISTORY_WINDOW);
    input.value = "";
    setStatus(`Respuesta en ${((performance.now() - started) / 1000).toFixed(1)} s`);
  } catch {
    row.remove();
    // Preserve the unsent question to allow a retry, without adding it to history.
    setStatus("No se pudo obtener una respuesta. Comprobá Ollama y la API, e intentá de nuevo.", true);
    void checkHealth();
  } finally {
    setPending(false);
    input.focus();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  void submitQuestion();
});
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
reset.addEventListener("click", resetConversation);
for (const button of suggestions) {
  button.addEventListener("click", () => {
    if (pending) return;
    input.value = button.dataset.question;
    input.focus();
  });
}
resetConversation();
void checkHealth();
