"""Small terminal client for the same local /predict API as the web chat."""

import requests

from app.chatbot.conversation import HISTORY_WINDOW

URL = "http://127.0.0.1:8000/predict"


def main():
    print("\n Asistente Médico — demo educativa")
    print("Escribir 'salir' para terminar o 'reiniciar' para limpiar el historial.\n")
    history = []

    while True:
        try:
            question = input("User: ").strip()
            if question.lower() in ("salir", "exit"):
                break
            if question.lower() == "reiniciar":
                history.clear()
                print("Nueva conversación.\n")
                continue
            if not question:
                continue
            if len(question) > 2000:
                print("La pregunta no debe superar los 2000 caracteres.\n")
                continue

            messages = [*history[-HISTORY_WINDOW:], {"role": "user", "content": question}]
            response = requests.post(URL, json={"messages": messages}, timeout=620)
            if response.status_code != 200:
                print(f"Error {response.status_code}: {response.text}")
                continue

            data = response.json()
            bot_reply = data["response"]
            print(f"BOT: {bot_reply}\n")
            if data["sources"]:
                print("SOURCES:")
                for source in data["sources"]:
                    print(f"- {source['source']} — {source['title']} / {source['section']}")
                    print(f"  {source['source_url']}")
                print()
            history = [*messages, {"role": "assistant", "content": bot_reply}][-HISTORY_WINDOW:]

        except requests.exceptions.RequestException:
            print("ERROR: No se pudo obtener una respuesta. Comprobá la API y Ollama.")
        except (EOFError, KeyboardInterrupt):
            break


if __name__ == "__main__":
    main()
