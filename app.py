import os
import re
import base64
import traceback
from io import BytesIO

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mnist_cnn_model.keras")

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

model = None


def load_model():
    global model
    try:
        model = keras.models.load_model(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
        traceback.print_exc()


def preprocess_image(image_data: str) -> np.ndarray:
    image_data = re.sub(r"^data:image\/[a-zA-Z]+;base64,", "", image_data)
    image_bytes = base64.b64decode(image_data)

    img = Image.open(BytesIO(image_bytes)).convert("L")
    img = img.resize((28, 28), Image.LANCZOS)

    img_array = np.array(img, dtype="float32") / 255.0
    img_array = np.expand_dims(img_array, axis=(0, -1))
    return img_array



load_model()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Check server logs."}), 500

    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image data provided."}), 400

    try:
        img_array = preprocess_image(data["image"])
        predictions = model.predict(img_array, verbose=0)[0]

        digit = int(np.argmax(predictions))
        confidence = float(np.max(predictions)) * 100
        all_probs = {str(i): round(float(predictions[i]) * 100, 2) for i in range(10)}

        return jsonify({
            "digit": digit,
            "confidence": round(confidence, 2),
            "all_probs": all_probs,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
