"""
app.py - Servidor web del chatbot
Uso: python app.py
Abrir http://localhost:5000 en el navegador.
Asegúrate de ejecutar train.py primero para generar el modelo.
"""

import json
import pickle
import random
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from flask import Flask, request, jsonify, render_template

# Umbral de similitud coseno mínimo para aceptar una predicción
SIMILARITY_THRESHOLD = 0.40

app = Flask(__name__)

# Cargar modelo e intenciones al arrancar
if not os.path.exists("model.pkl"):
    raise FileNotFoundError("No se encontró model.pkl. Ejecuta 'python train.py' primero.")

with open("model.pkl", "rb") as f:
    _data = pickle.load(f)

with open("intents.json", "r", encoding="utf-8") as f:
    intents_data = json.load(f)

print("Cargando encoder...")
encoder = SentenceTransformer(_data["model_name"])
embeddings = _data["embeddings"]
labels = _data["labels"]
print("Encoder listo.")


def cosine_similarity(a, b):
    """Similitud coseno entre un vector y una matriz de vectores."""
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a_norm @ b_norm.T)


def get_response(user_input):
    """Encuentra la intención más cercana y retorna una respuesta aleatoria."""
    user_embedding = encoder.encode([user_input], convert_to_numpy=True)[0]
    similarities = cosine_similarity(user_embedding, embeddings)

    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])

    predicted_tag = labels[best_idx] if best_score >= SIMILARITY_THRESHOLD else "desconocido"

    for intent in intents_data["intents"]:
        if intent["tag"] == predicted_tag:
            return random.choice(intent["responses"])

    return "No tengo una respuesta para eso."


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Mensaje vacío"}), 400

    response = get_response(user_message)
    return jsonify({"response": response})


if __name__ == "__main__":
    print("Servidor iniciado en http://localhost:5000")
    app.run(debug=False, port=5000)
