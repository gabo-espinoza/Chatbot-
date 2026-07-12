"""
chat.py - Interfaz de línea de comandos del chatbot
Uso: python chat.py
Asegúrate de ejecutar train.py primero para generar el modelo.
"""

import json
import pickle
import random
import os
import numpy as np
from sentence_transformers import SentenceTransformer

# Umbral de similitud coseno mínimo para aceptar una predicción
SIMILARITY_THRESHOLD = 0.40


def cosine_similarity(a, b):
    """Similitud coseno entre un vector y una matriz de vectores."""
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a_norm @ b_norm.T)


def load_resources():
    """Carga el modelo entrenado y las intenciones."""
    if not os.path.exists("model.pkl"):
        print("Error: No se encontró el modelo. Ejecuta 'python train.py' primero.")
        exit(1)

    with open("model.pkl", "rb") as f:
        data = pickle.load(f)

    with open("intents.json", "r", encoding="utf-8") as f:
        intents_data = json.load(f)

    encoder = SentenceTransformer(data["model_name"])
    return encoder, data["embeddings"], data["labels"], intents_data


def get_response(encoder, embeddings, labels, intents_data, user_input):
    """Encuentra la intención más cercana y retorna una respuesta aleatoria."""
    user_embedding = encoder.encode([user_input], convert_to_numpy=True)[0]
    similarities = cosine_similarity(user_embedding, embeddings)

    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])

    predicted_tag = labels[best_idx] if best_score >= SIMILARITY_THRESHOLD else "desconocido"

    for intent in intents_data["intents"]:
        if intent["tag"] == predicted_tag:
            return random.choice(intent["responses"]), predicted_tag, best_score

    return "No tengo una respuesta para eso.", "desconocido", 0.0


def print_banner():
    """Muestra el banner de bienvenida."""
    print("=" * 50)
    print("           CHATBOT EN PYTHON")
    print("=" * 50)
    print("  Escribe 'salir' o 'exit' para terminar.")
    print("=" * 50)
    print()


def main():
    print_banner()

    print("Cargando modelo y datos...")
    encoder, embeddings, labels, intents_data = load_resources()
    print("Listo. Puedes empezar a chatear.\n")

    while True:
        try:
            user_input = input("Tu: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("salir", "exit", "quit"):
                print("Bot: Hasta luego.")
                break

            response, tag, score = get_response(encoder, embeddings, labels, intents_data, user_input)
            print(f"Bot: {response}\n")

        except KeyboardInterrupt:
            print("\nBot: Hasta luego.")
            break


if __name__ == "__main__":
    main()
