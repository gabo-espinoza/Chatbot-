"""
train.py - Genera los embeddings semánticos del chatbot
Uso: python train.py

La primera vez descarga el modelo (~470 MB). Las siguientes ejecuciones usan la caché local.
"""

import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def load_intents(filepath="intents.json"):
    """Carga el archivo de intenciones."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_training_data(intents_data):
    """Extrae patrones y etiquetas, excluyendo la categoría 'desconocido'."""
    patterns = []
    labels = []

    for intent in intents_data["intents"]:
        tag = intent["tag"]
        if tag == "desconocido":
            continue
        for pattern in intent["patterns"]:
            patterns.append(pattern)
            labels.append(tag)

    return patterns, labels


def main():
    print("Cargando intenciones...")
    intents_data = load_intents()

    print("Preparando datos...")
    patterns, labels = prepare_training_data(intents_data)
    print(f"  {len(patterns)} patrones encontrados, {len(set(labels))} categorias")

    print(f"Cargando modelo '{MODEL_NAME}'...")
    print("  (La primera vez puede tardar varios minutos mientras descarga ~470 MB)")
    encoder = SentenceTransformer(MODEL_NAME)

    print("Calculando embeddings...")
    embeddings = encoder.encode(patterns, show_progress_bar=True, convert_to_numpy=True)

    print("Guardando modelo...")
    data = {
        "model_name": MODEL_NAME,
        "embeddings": embeddings,
        "labels": labels,
    }
    with open("model.pkl", "wb") as f:
        pickle.dump(data, f)

    print("Modelo guardado en: model.pkl")
    print("Entrenamiento completado. Ya puedes ejecutar chat.py o app.py")


if __name__ == "__main__":
    main()
