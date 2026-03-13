import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from PIL import Image
import io
import base64

# Try to import TensorFlow, but provide fallback if it fails
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    TF_AVAILABLE = True
except ImportError:
    print("TensorFlow import failed. Running in demo mode without TensorFlow.")
    TF_AVAILABLE = False

app = Flask(__name__)

# Global variables
model = None
class_names = [
    'actinic keratoses', 'basal cell carcinoma', 
    'benign keratosis-like lesions', 'dermatofibroma', 
    'melanoma', 'melanocytic nevi', 'vascular lesions'
]

def load_model_from_file():
    """Load the trained model"""
    global model
    model_path = 'models/mobilenetv2_model_final.h5'
    
    if not TF_AVAILABLE:
        print("Running in demo mode without TensorFlow.")
        model = None
        return
        
    # Check if model exists, if not, use a placeholder
    if os.path.exists(model_path):
        model = load_model(model_path)
        print(f"Model loaded from {model_path}")
    else:
        print(f"Model not found at {model_path}. Using placeholder for demo.")
        # Create a simple model for demonstration
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(224, 224, 3)),
            tf.keras.layers.Conv2D(16, 3, activation='relu'),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(len(class_names), activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy')

def preprocess_image(img):
    """Preprocess the image for model prediction"""
    # Resize image to 224x224
    img = img.resize((224, 224))
    
    if TF_AVAILABLE:
        # Convert to array and normalize
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    else:
        # Just return the resized image for demo mode
        return img

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and make prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    try:
        # Read and preprocess the image
        img = Image.open(io.BytesIO(file.read()))
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        if not TF_AVAILABLE:
            # Demo mode - return random predictions
            import random
            pred_class = random.randint(0, len(class_names)-1)
            confidence = random.uniform(0.7, 0.99)
            
            # Get random top 3 predictions
            top_indices = random.sample(range(len(class_names)), 3)
            top_results = [
                {'class': class_names[i], 'probability': random.uniform(0.1, 0.9) if i != pred_class else confidence}
                for i in top_indices
            ]
            
            return jsonify({
                'prediction': class_names[pred_class],
                'confidence': confidence,
                'top_results': top_results,
                'image': img_str,
                'demo_mode': True
            })
        else:
            # Real prediction with TensorFlow
            img_array = preprocess_image(img)
            predictions = model.predict(img_array)
            pred_class = np.argmax(predictions[0])
            confidence = float(predictions[0][pred_class])
            
            # Get top 3 predictions
            top_indices = np.argsort(predictions[0])[-3:][::-1]
            top_results = [
                {'class': class_names[i], 'probability': float(predictions[0][i])}
                for i in top_indices
            ]
            
            return jsonify({
                'prediction': class_names[pred_class],
                'confidence': confidence,
                'top_results': top_results,
                'image': img_str
            })
    
    except Exception as e:
        return jsonify({'error': str(e)})

# Create templates directory and HTML file
os.makedirs('templates', exist_ok=True)
with open('templates/index.html', 'w') as f:
    f.write('''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Skin Disease Classification</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1000px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            border-radius: 8px;
            padding: 30px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        h1 {
            color: #2c3e50;
            text-align: center;
            margin-bottom: 30px;
        }
        .upload-section {
            text-align: center;
            margin-bottom: 30px;
        }
        .file-input {
            display: none;
        }
        .upload-btn {
            background-color: #3498db;
            color: white;
            padding: 12px 24px;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 16px;
            transition: background-color 0.3s;
        }
        .upload-btn:hover {
            background-color: #2980b9;
        }
        .preview-container {
            display: flex;
            justify-content: space-between;
            margin-top: 30px;
        }
        .image-preview {
            width: 48%;
            text-align: center;
        }
        .results {
            width: 48%;
            padding: 20px;
            background-color: #f9f9f9;
            border-radius: 8px;
        }
        .preview-image {
            max-width: 100%;
            max-height: 300px;
            border-radius: 8px;
        }
        .result-item {
            margin-bottom: 10px;
            padding: 10px;
            background-color: white;
            border-radius: 4px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        }
        .progress-bar {
            height: 20px;
            background-color: #ecf0f1;
            border-radius: 10px;
            margin-top: 5px;
            overflow: hidden;
        }
        .progress {
            height: 100%;
            background-color: #2ecc71;
            border-radius: 10px;
        }
        .disclaimer {
            margin-top: 30px;
            padding: 15px;
            background-color: #fadbd8;
            border-left: 4px solid #e74c3c;
            font-size: 14px;
        }
        .demo-mode {
            margin-top: 20px;
            padding: 15px;
            background-color: #d6eaf8;
            border-left: 4px solid #3498db;
            font-size: 14px;
            display: none;
        }
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
        }
        .spinner {
            border: 4px solid rgba(0, 0, 0, 0.1);
            width: 36px;
            height: 36px;
            border-radius: 50%;
            border-left-color: #3498db;
            animation: spin 1s linear infinite;
            display: inline-block;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Skin Disease Classification</h1>
        
        <div class="upload-section">
            <input type="file" id="file-input" class="file-input" accept="image/*">
            <button class="upload-btn" id="upload-btn">Upload Skin Image</button>
        </div>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing image...</p>
        </div>
        
        <div class="demo-mode" id="demo-mode">
            <strong>Demo Mode:</strong> Running without TensorFlow. Predictions are simulated for demonstration purposes.
        </div>
        
        <div class="preview-container" id="preview-container" style="display: none;">
            <div class="image-preview">
                <h3>Uploaded Image</h3>
                <img id="preview-image" class="preview-image" src="" alt="Preview">
            </div>
            
            <div class="results">
                <h3>Classification Results</h3>
                <div id="results-container"></div>
            </div>
        </div>
        
        <div class="disclaimer">
            <strong>Disclaimer:</strong> This tool is for educational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider for any medical concerns.
        </div>
    </div>

    <script>
        document.addEventListener('DOMContentLoaded', function() {
            const fileInput = document.getElementById('file-input');
            const uploadBtn = document.getElementById('upload-btn');
            const previewContainer = document.getElementById('preview-container');
            const previewImage = document.getElementById('preview-image');
            const resultsContainer = document.getElementById('results-container');
            const loading = document.getElementById('loading');
            const demoMode = document.getElementById('demo-mode');
            
            uploadBtn.addEventListener('click', function() {
                fileInput.click();
            });
            
            fileInput.addEventListener('change', function(e) {
                if (e.target.files.length > 0) {
                    const file = e.target.files[0];
                    const reader = new FileReader();
                    
                    reader.onload = function(e) {
                        previewImage.src = e.target.result;
                    };
                    
                    reader.readAsDataURL(file);
                    
                    // Show loading
                    loading.style.display = 'block';
                    previewContainer.style.display = 'none';
                    
                    // Upload and get prediction
                    uploadImage(file);
                }
            });
            
            function uploadImage(file) {
                const formData = new FormData();
                formData.append('file', file);
                
                fetch('/predict', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    // Hide loading
                    loading.style.display = 'none';
                    previewContainer.style.display = 'flex';
                    
                    if (data.error) {
                        resultsContainer.innerHTML = `<div class="result-item">Error: ${data.error}</div>`;
                        return;
                    }
                    
                    // Show demo mode notification if applicable
                    if (data.demo_mode) {
                        demoMode.style.display = 'block';
                    } else {
                        demoMode.style.display = 'none';
                    }
                    
                    // Display results
                    let resultsHTML = `
                        <div class="result-item">
                            <h4>Primary Diagnosis:</h4>
                            <p>${data.prediction}</p>
                            <p>Confidence: ${(data.confidence * 100).toFixed(2)}%</p>
                            <div class="progress-bar">
                                <div class="progress" style="width: ${data.confidence * 100}%"></div>
                            </div>
                        </div>
                        <h4>Alternative Possibilities:</h4>
                    `;
                    
                    data.top_results.slice(1).forEach(result => {
                        resultsHTML += `
                            <div class="result-item">
                                <p>${result.class}: ${(result.probability * 100).toFixed(2)}%</p>
                                <div class="progress-bar">
                                    <div class="progress" style="width: ${result.probability * 100}%"></div>
                                </div>
                            </div>
                        `;
                    });
                    
                    resultsContainer.innerHTML = resultsHTML;
                })
                .catch(error => {
                    loading.style.display = 'none';
                    resultsContainer.innerHTML = `<div class="result-item">Error: ${error.message}</div>`;
                    previewContainer.style.display = 'flex';
                });
            }
        });
    </script>
</body>
</html>
    ''')

if __name__ == '__main__':
    # Load model
    load_model_from_file()
    
    # Run app
    print("Starting web server at http://localhost:5000")
    app.run(debug=True)