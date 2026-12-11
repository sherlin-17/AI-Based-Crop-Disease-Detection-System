import os
import io
import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from app import load_model
from utils import clean_image, get_prediction, format_api_results

app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)

MODEL_PATH = 'model.h5'
print("Loading TensorFlow CNN Ensemble Model (Xception + DenseNet121)...")
model = None

try:
    model = load_model(MODEL_PATH)
    print("[SUCCESS] Model successfully loaded into memory!")
except Exception as e:
    print("[ERROR] Error loading model:", str(e))

@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    if os.path.exists(os.path.join('frontend', path)):
        return send_from_directory('frontend', path)
    return send_from_directory('frontend', 'index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "online",
        "service": "CropCare AI REST API",
        "model_loaded": model is not None,
        "input_shape": [512, 512, 3]
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"status": "error", "message": "ML Model is not loaded"}), 500

    if 'image' not in request.files and 'file' not in request.files:
        return jsonify({"status": "error", "message": "No leaf image file uploaded"}), 400

    file = request.files.get('image') or request.files.get('file')
    if not file or file.filename == '':
        return jsonify({"status": "error", "message": "Selected file is empty"}), 400

    try:
        # Read image
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Preprocess
        cleaned_img = clean_image(image)

        # Run inference
        predictions, predictions_arr = get_prediction(model, cleaned_img)
        
        # Format response with severity calculation
        result = format_api_results(predictions, predictions_arr, cleaned_img)
        
        return jsonify(result)
        
    except Exception as e:
        print("Prediction error:", str(e))
        return jsonify({
            "status": "error",
            "message": f"Failed to process leaf image: {str(e)}"
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5050))
    print(f"\n=======================================================")
    print(f"🌱 CropCare AI Server Running at: http://localhost:{port}")
    print(f"=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=False)
