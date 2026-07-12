# Chatbot en Python

Chatbot en Python con comprensión semántica del lenguaje. Utiliza Sentence Transformers para entender el significado de los mensajes, no solo palabras clave exactas. Incluye interfaz web y acceso por línea de comandos.

## Arquitectura

```
chatbot/
├── intents.json      -> Base de conocimiento (patrones y respuestas)
├── train.py          -> Calcula y guarda los embeddings semánticos
├── chat.py           -> Interfaz de línea de comandos
├── app.py            -> Servidor web Flask
├── templates/
│   └── index.html    -> Interfaz web del chatbot
├── requirements.txt  -> Dependencias del proyecto
└── model.pkl         -> Embeddings guardados (se genera al ejecutar train.py)
```

## Funcionamiento

`intents.json` define categorías (tags), patrones de entrada y respuestas posibles. `train.py` usa el modelo `paraphrase-multilingual-MiniLM-L12-v2` para convertir cada patrón en un vector semántico (embedding) y los guarda en `model.pkl`. Al recibir un mensaje, el chatbot calcula el embedding del texto del usuario y busca el patrón más similar usando similitud coseno. Esto permite entender variaciones del lenguaje sin haberlas entrenado explícitamente.

## Instalación

```bash
# 1. Crear entorno virtual
python -m venv venv

# En Windows:
venv\Scripts\activate

# En Linux/Mac:
source venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt
```

## Uso

```bash
# Paso 1: Generar embeddings (obligatorio antes de iniciar)
# La primera vez descarga el modelo (~470 MB)
python train.py

# Opcion A: Interfaz web
python app.py
# Abrir http://localhost:5000 en el navegador

# Opcion B: Linea de comandos
python chat.py
```


## Personalización

Para agregar nuevas categorías, edita `intents.json` siguiendo esta estructura:

```json
{
  "tag": "nombre_categoria",
  "patterns": ["pregunta 1", "pregunta 2"],
  "responses": ["respuesta 1", "respuesta 2"]
}
```

Luego vuelve a ejecutar `python train.py` para recalcular los embeddings con los nuevos datos.
