import numpy as np
from flask import Flask, request, render_template, jsonify
from tensorflow import keras
from PIL import Image

# 1. Cargar modelo entrenado
model = keras.models.load_model("modelo_gato_vs_perro.h5")

# 2. Inicializar Flask
app = Flask(__name__)

# 3. Clases
class_names = ["Gato 🐱", "Perro 🐶"]

# 4. Preprocesar imagen
def preprocess_image(image, target_size=(180, 180)):
    image = image.resize(target_size)
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# 5. Página principal
@app.route("/")
def index():
    return render_template("chat.html")

# 6. Endpoint para predicción
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"response": "No enviaste ninguna imagen."})
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"response": "El archivo está vacío."})

    image = Image.open(file.stream).convert("RGB")
    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)[0][0]
    result = class_names[1] if prediction > 0.5 else class_names[0]

    return jsonify({"response": f"Parece un {result} (confianza: {prediction:.4f})"})

if __name__ == "__main__":
    app.run(debug=True)
