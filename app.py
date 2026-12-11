from flask import Flask, request, jsonify, render_template
import numpy as np
import base64
import os
from io import BytesIO
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

# 1. Load the trained weights
weights_path = os.path.join(BASE_DIR, "mnist_weights.npz")
with np.load(weights_path) as weights:
    W1, b1, W2, b2 = weights['W1'], weights['b1'], weights['W2'], weights['b2']

# 2. Recreate your mathematical functions
def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return expZ / np.sum(expZ, axis=0, keepdims=True)

def forward_prop(W1, b1, W2, b2, X):
    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = softmax(Z2)
    return A2

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 3. Receive the image from the frontend
        data = request.get_json(silent=True)
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data received'}), 400

        raw_image = data['image']
        image_data = raw_image.split(',', 1)[1] if ',' in raw_image else raw_image

        # 4. Decode and composite over solid black to match MNIST format
        image = Image.open(BytesIO(base64.b64decode(image_data)))
        if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
            rgba = image.convert('RGBA')
            background = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
            image = Image.alpha_composite(background, rgba)
        image = image.convert('L')  # Convert to grayscale

        resample = getattr(Image, 'Resampling', Image).LANCZOS
        image = image.resize((28, 28), resample)  # Resize to 28x28 pixels

        # 5. Format into the (784, 1) matrix and normalize
        img_array = np.array(image)
        if img_array.max() == 0:
            return jsonify({'error': 'Please draw a digit before predicting'}), 400

        X_input = img_array.reshape(784, 1) / 255.0

        # 6. Run forward propagation
        A2 = forward_prop(W1, b1, W2, b2, X_input)
        prediction = int(np.argmax(A2, axis=0)[0])
        confidence = float(A2[prediction, 0])

        return jsonify({
            'prediction': prediction,
            'confidence': round(confidence * 100, 1)
        })
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)