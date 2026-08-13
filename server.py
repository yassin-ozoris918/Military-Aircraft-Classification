import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
from PIL import Image

# Suppress terminal warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)
CORS(app) 

print("Initializing AeroClassify Central Server...")
print("Loading AI Brain (EfficientNet)...")
model = tf.keras.models.load_model('military_aircraft_brain.keras')
class_names = ['A10', 'C130', 'F16', 'V22']

# ==========================================
# TACTICAL DATABASE (Now with Origin Country)
# ==========================================
AIRCRAFT_DATABASE = {
    'A10': {
        'name': 'A-10 Thunderbolt II (Warthog)',
        'country': 'United States (Fairchild Republic)',
        'role': 'Close Air Support / Ground Attack',
        'speed': '420 mph (Mach 0.56)',
        'detail': 'Famous for its 30mm GAU-8 Avenger rotary cannon. Designed to survive heavy anti-aircraft fire with titanium armor protecting the pilot.'
    },
    'C130': {
        'name': 'C-130 Hercules',
        'country': 'United States (Lockheed Martin)',
        'role': 'Tactical Airlift',
        'speed': '370 mph (Mach 0.48)',
        'detail': 'The longest continuously produced military aircraft in history. Capable of landing on rough, dirt airstrips to deliver troops and cargo.'
    },
    'F16': {
        'name': 'F-16 Fighting Falcon',
        'country': 'United States (General Dynamics / Lockheed)',
        'role': 'Multirole Fighter',
        'speed': '1,500 mph (Mach 2.0)',
        'detail': 'A highly maneuverable supersonic fighter. It was the first fighter aircraft specifically built to pull 9-G maneuvers.'
    },
    'V22': {
        'name': 'V-22 Osprey',
        'country': 'United States (Bell Boeing)',
        'role': 'Tiltrotor Transport',
        'speed': '316 mph',
        'detail': 'Combines the vertical takeoff and hovering capabilities of a helicopter with the speed and range of a fixed-wing turboprop airplane.'
    }
}
print("Server Ready! Listening on Port 5000...")

@app.route('/analyze', methods=['POST'])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    image = Image.open(file.stream).convert('RGB')
    
    # 1. Prepare Image
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    img_array_expanded = tf.expand_dims(img_array, 0)

    # 2. Predict
    preds = model.predict(img_array_expanded)
    winning_index = int(np.argmax(preds[0]))
    predicted_class = class_names[winning_index]
    confidence = float(preds[0][winning_index] * 100)

    target_intel = AIRCRAFT_DATABASE[predicted_class]

    # 3. Bulletproof Grad-CAM Math
    with tf.GradientTape() as tape:
        x = img_array_expanded
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer): continue
            try: x = layer(x, training=False)
            except TypeError: x = layer(x)
            if layer.name == 'efficientnetb0':
                conv_outputs = x
                tape.watch(conv_outputs)
        loss = x[:, winning_index]
        
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    # 4. Generate Heatmap Image
    original_img_cv = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    superimposed_img = cv2.addWeighted(heatmap_colored, 0.4, original_img_cv, 0.6, 0)
    
    # Encode for web transmission
    _, buffer = cv2.imencode('.jpg', superimposed_img)
    encoded_image = base64.b64encode(buffer).decode('utf-8')

    # Send data to Frontend
    return jsonify({
        'classification': predicted_class,
        'confidence': f"{confidence:.2f}%",
        'heatmap_image': f"data:image/jpeg;base64,{encoded_image}",
        'intel': target_intel
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)