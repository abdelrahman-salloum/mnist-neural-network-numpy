# mnist-neural-network-numpy
Two-layer neural network implemented from scratch in NumPy achieving 96.46% test accuracy on MNIST.
# MNIST Digit Recognizer (Neural Network from Scratch in NumPy)

An interactive handwritten digit recognition web application powered by a two-layer neural network built from scratch using only **NumPy** (no PyTorch or TensorFlow), achieving **96.46% test accuracy** on the MNIST dataset.

## Architecture & Implementation
- **Network Topology:** `784 (Input) → 128 (Hidden, tanh) → 10 (Output, softmax)`
- **Forward Propagation:** Implemented purely in NumPy (`W1`, `b1`, `W2`, `b2` stored in `mnist_weights.npz`) with numerically stable softmax.
- **Interactive Frontend:** HTML5 280×280 drawing canvas supporting both mouse and touch input.
- **Inference Pipeline:** Flask backend decodes Base64 canvas drawings, composites onto a solid black background, converts to grayscale, downsamples to 28×28 using LANCZOS resampling, normalizes pixel values to `[0, 1]`, and returns the predicted digit with confidence score.

## How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start the server:
```bash
python app.py
```

3. Open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` in your browser, draw a digit (0–9), and click **Predict**.

## Project Structure
```text
├── app.py                 # Flask server & NumPy forward propagation
├── mnist_weights.npz      # Trained network parameters (W1, b1, W2, b2)
├── requirements.txt       # Python dependencies
└── templates/
    └── index.html         # Interactive HTML5 drawing canvas
