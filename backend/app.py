from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import os, base64, requests

from model import load_model, predict
from gemini_helper import get_explanation
from elevenlabs_helper import text_to_speech

load_dotenv()

app = Flask(__name__)
CORS(app)  # allows React (different port) to talk to Flask

# Load the ML model once at startup
print("Loading model...")
model = load_model()
print("Model ready.")

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    image_file = request.files['image']
    image_bytes = image_file.read()
    
    # Step 1: ML classification
    predictions = predict(image_bytes, model)
    top_result = predictions[0]
    
    # Step 2: Get patient symptoms from form (optional)
    symptoms = request.form.get('symptoms', 'No symptoms provided')
    language = request.form.get('language', 'English')
    
    # Step 3: Gemini explanation
    explanation = get_explanation(
        condition=top_result['condition'],
        confidence=top_result['confidence'],
        symptoms=symptoms,
        language=language
    )
    
    # Step 4: ElevenLabs voice
    audio_base64 = text_to_speech(explanation)
    
    return jsonify({
        "predictions": predictions,
        "explanation": explanation,
        "audio": audio_base64,
        "top_condition": top_result['condition'],
        "top_confidence": top_result['confidence']
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)