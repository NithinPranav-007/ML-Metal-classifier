import os
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import tensorflow as tf
from PIL import Image
import io

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_PATH = 'models/metal_classifier.tflite'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the TFLite model and allocate tensors
interpreter = None
input_details = None
output_details = None
class_names = None

# Initialize the model
def init_model():
    global interpreter, input_details, output_details, class_names
    
    # Load the TFLite model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    
    # Get input and output tensors
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Load class names
    model_dir = os.path.dirname(MODEL_PATH) if os.path.dirname(MODEL_PATH) else 'models'
    class_indices_path = os.path.join(model_dir, 'class_indices.npy')
    
    if not os.path.exists(class_indices_path):
        raise FileNotFoundError(f"Class indices file not found at {class_indices_path}")
    
    class_indices = np.load(class_indices_path, allow_pickle=True).item()
    class_names = {v: k for k, v in class_indices.items()}

# Check if file extension is allowed
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Preprocess image for inference
def preprocess_image(image, target_size=(128, 128)):
    """Preprocess the image for inference."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize and normalize
    image = image.resize(target_size)
    image_array = np.array(image, dtype=np.float32) / 255.0
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

# API endpoint for image classification
@app.route('/predict', methods=['POST'])
def predict():
    # Check if the post request has the file part
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # If user does not select file
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Read the image
            image = Image.open(io.BytesIO(file.read()))
            
            # Preprocess the image
            input_data = preprocess_image(image)
            
            # Set the tensor to point to the input data
            interpreter.set_tensor(input_details[0]['index'], input_data)
            
            # Run inference
            interpreter.invoke()
            
            # Get the output tensor
            predictions = interpreter.get_tensor(output_details[0]['index'])[0]
            
            # Get the predicted class and confidence
            predicted_class_idx = int(np.argmax(predictions))
            confidence = float(predictions[predicted_class_idx])
            class_name = class_names.get(predicted_class_idx, 'Unknown')
            
            # Prepare the response
            response = {
                'metal': class_name,
                'confidence': confidence,
                'probabilities': {
                    class_names.get(i, 'Unknown'): float(prob) 
                    for i, prob in enumerate(predictions)
                } 
            }
            
            return jsonify(response)
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'File type not allowed'}), 400

# Simple HTML page for testing
@app.route('/', methods=['GET'])
def index():
    return """
    <!doctype html>
    <html>
    <head>
        <title>Metal Classification API</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .container { margin-top: 50px; text-align: center; }
            .upload-form { margin: 20px 0; }
            .result { margin-top: 20px; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
            .hidden { display: none; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Metal Classification API</h1>
            <p>Upload an image to classify the type of metal</p>
            
            <div class="upload-form">
                <form id="uploadForm" enctype="multipart/form-data">
                    <input type="file" name="file" accept=".jpg,.jpeg,.png" required>
                    <button type="submit">Classify</button>
                </form>
            </div>
            
            <div id="result" class="result hidden">
                <h3>Result</h3>
                <p><strong>Metal:</strong> <span id="metal"></span></p>
                <p><strong>Confidence:</strong> <span id="confidence"></span></p>
                <div id="probabilities"></div>
            </div>
            
            <div id="error" class="error" style="color: red;"></div>
        </div>
        
        <script>
            document.getElementById('uploadForm').addEventListener('submit', async (e) => {
                e.preventDefault();
                
                const formData = new FormData();
                formData.append('file', document.querySelector('input[type=file]').files[0]);
                
                const resultDiv = document.getElementById('result');
                const errorDiv = document.getElementById('error');
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    
                    if (!response.ok) {
                        const error = await response.json();
                        throw new Error(error.error || 'Failed to process image');
                    }
                    
                    const data = await response.json();
                    
                    // Display results
                    document.getElementById('metal').textContent = data.metal;
                    document.getElementById('confidence').textContent = 
                        (data.confidence * 100).toFixed(2) + '%';
                    
                    // Display probabilities
                    const probsDiv = document.getElementById('probabilities');
                    probsDiv.innerHTML = '<strong>Probabilities:</strong><br>' + 
                        Object.entries(data.probabilities)
                            .map(([metal, prob]) => 
                                `${metal}: ${(prob * 100).toFixed(2)}%`)
                            .join('<br>');
                    
                    resultDiv.classList.remove('hidden');
                    errorDiv.textContent = '';
                    
                } catch (error) {
                    errorDiv.textContent = 'Error: ' + error.message;
                    resultDiv.classList.add('hidden');
                }
            });
        </script>
    </body>
    </html>
    """

if __name__ == '__main__':
    # Initialize the model when the app starts
    try:
        init_model()
        print("Model loaded successfully")
        print(f"Available classes: {class_names}")
    except Exception as e:
        print(f"Error loading model: {e}")
        exit(1)
    
    # Run the Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)
