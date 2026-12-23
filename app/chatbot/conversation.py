"""Deterministic Spanish dialogue routing and bounded topic recovery.

The previous user topic resolves a short follow-up; it is never evidence.
No language model or retrieval is invoked by this module.
"""

import re
import unicodedata

HISTORY_WINDOW = 12  # Previous messages (user and assistant combined).
MAX_TOPIC_CHARS = 400

INTRO_RESPONSE = (
    "¡Hola! Soy un asistente de información médica general y de trámites "
    "de Demo Health Clinic. Puedo responder preguntas con la información de "
    "mi base de conocimientos. No tengo acceso a historias clínicas, "
    "resultados personales ni turnos individuales, y no realizo diagnósticos."
)
THANKS_RESPONSE = "¡De nada! Si tenés otra pregunta, podés hacerla."
CLARIFY_RESPONSE = "¿Sobre qué tema o trámite me preguntás? Así puedo buscar la información adecuada."

_GREETINGS = {"hola", "buen dia", "buenos dias", "buenas", "buenas tardes", "buenas noches"}
_CAPABILITIES = {
    "en que me podes ayudar", "en que me puedes ayudar", "en que puedes ayudarme",
    "en que podes ayudarme", "como me podes ayudar", "como me puedes ayudar",
    "que podes hacer", "que puedes hacer", "que haces", "quien sos",
    "quien eres", "para que servis", "para que sirves", "como funciona esto",
    "que tipo de preguntas puedo hacerte",
}
_THANKS = {
    "gracias", "muchas gracias", "perfecto gracias", "genial gracias",
    "ok gracias", "ok", "dale", "perfecto",
}

# Full matches, not arbitrary "y ..." prefixes: a separate, explicit question
# should not be dragged back to the previous topic.
_FOLLOW_UP = re.compile(
    r"(?:y )?(?:"
    r"cuanto (?:tiempo )?(?:demora|tarda|lleva|dura|cuesta)(?: en (?:estar listo|procesarse|completarse))?"
    r"|que (?:necesito(?: llevar| presentar)?|tengo que (?:llevar|presentar)|requisitos hay|documentos necesito|documentacion necesito|significa eso)"
    r"|como (?:lo|la) (?:hago|solicito|pido|obtengo|consigo|tramito|recibo)"
    r"|donde (?:lo|la) (?:hago|solicito|pido|retiro|consigo|recibo)"
    r"|cuando (?:lo|la) (?:recibo|retiro|puedo retirar)"
    r"|(?:como|cuando|donde|cuanto)"
    r"|(?:me podes|me puedes|podrias) (?:explicar eso|dar mas detalles)"
    r"|(?:eso|esto) (?:cuanto demora|cuanto tarda|cuanto cuesta|es normal)"
    r"|(?:para|en) (?:ninos|ninas|adultos|adultos mayores|embarazadas)"
    r")"
)

def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def social_response(question: str) -> str | None:
    normalized = _normalize(question)
    if normalized in _GREETINGS or normalized in _CAPABILITIES:
        return INTRO_RESPONSE
    if any(normalized == f"{greeting} {capability}"
           for greeting in _GREETINGS for capability in _CAPABILITIES):
        return INTRO_RESPONSE
    if normalized in _THANKS:
        return THANKS_RESPONSE
    return None


def is_follow_up(question: str) -> bool:
    return _FOLLOW_UP.fullmatch(_normalize(question)) is not None


def recent_topic(history: list[dict[str, str]]) -> str | None:
    # Walk back through consecutive recognized follow-ups, greetings and
    # thanks, stopping at the most recent independent user turn.
    for message in reversed(history[-HISTORY_WINDOW:]):
        if message.get("role") != "user":
            continue
        content = message.get("content", "").strip()
        if not content or social_response(content) or is_follow_up(content):
            continue
        return content[:MAX_TOPIC_CHARS]
    return None
