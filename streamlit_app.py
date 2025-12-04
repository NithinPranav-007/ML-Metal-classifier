import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
import os
import time

# Set page config
st.set_page_config(
    page_title="Metal Classification System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        max-width: 1000px;
        padding: 2rem;
    }
    .title {
        text-align: center;
        color: #1E88E5;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #f8f9fa;
        margin-top: 1rem;
        border-left: 5px solid #1E88E5;
    }
    .confidence-bar {
        height: 20px;
        background-color: #e0e0e0;
        border-radius: 10px;
        margin: 0.5rem 0;
        overflow: hidden;
    }
    .confidence-fill {
        height: 100%;
        background-color: #1E88E5;
        border-radius: 10px;
        transition: width 0.3s ease;
    }
    .camera-feed {
        border-radius: 0.5rem;
        overflow: hidden;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False

# Load the TFLite model and class names
@st.cache_resource
def load_model():
    model_path = 'models/metal_classifier.tflite'
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first.")
        return None, None
    
    # Load the TFLite model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Load class names
    model_dir = os.path.dirname(model_path) if os.path.dirname(model_path) else 'models'
    class_indices_path = os.path.join(model_dir, 'class_indices.npy')
    
    if not os.path.exists(class_indices_path):
        st.error(f"Class indices file not found at {class_indices_path}")
        return None, None
    
    class_indices = np.load(class_indices_path, allow_pickle=True).item()
    class_names = {v: k for k, v in class_indices.items()}
    
    return interpreter, class_names, input_details, output_details

def preprocess_image(image, target_size=(128, 128)):
    """Preprocess the image for inference."""
    if isinstance(image, str):
        image = Image.open(image)
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize and normalize
    image = image.resize(target_size)
    image_array = np.array(image, dtype=np.float32) / 255.0
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

def predict_image(interpreter, input_details, output_details, image):
    """Run inference on a single image."""
    # Set the tensor to point to the input data
    interpreter.set_tensor(input_details[0]['index'], image)
    
    # Run inference
    interpreter.invoke()
    
    # Get the output tensor
    predictions = interpreter.get_tensor(output_details[0]['index'])
    
    return predictions[0]

def main():
    st.title("🔍 Metal Classification System")
    st.markdown("---")
    
    # Load model and class names
    with st.spinner('Loading model...'):
        model_data = load_model()
    
    if model_data is None:
        st.error("Failed to load model. Please check the error message above.")
        return
    
    interpreter, class_names, input_details, output_details = model_data
    
    # Sidebar for model info
    with st.sidebar:
        st.header("Model Information")
        st.write("This model classifies metal types into the following categories:")
        for idx, name in class_names.items():
            st.write(f"- {name.capitalize()}")
        
        st.markdown("---")
        st.write("**Model Details**")
        st.write("- Input Shape: 128x128x3 (RGB)")
        st.write("- Framework: TensorFlow Lite")
        st.write("- Optimized for: CPU/Edge Devices")
        
        st.markdown("---")
        st.write("**How to Use**")
        st.write("1. Upload an image or use the webcam")
        st.write("2. Click 'Classify' to get predictions")
        st.write("3. View results with confidence scores")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Input")
        
        # Tabs for different input methods
        tab1, tab2 = st.tabs(["📁 Upload Image", "📷 Use Webcam"])
        
        with tab1:
            uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                if st.button("Classify Image"):
                    with st.spinner('Classifying...'):
                        # Preprocess the image
                        input_data = preprocess_image(image)
                        
                        # Make prediction
                        predictions = predict_image(interpreter, input_details, output_details, input_data)
                        
                        # Get the predicted class and confidence
                        predicted_class_idx = int(np.argmax(predictions))
                        confidence = float(predictions[predicted_class_idx])
                        class_name = class_names.get(predicted_class_idx, 'Unknown')
                        
                        # Display results
                        with col2:
                            st.subheader("Prediction Results")
                            st.markdown(f"""
                            <div class="prediction-box">
                                <h3 style="margin-top: 0;">{class_name.capitalize()}</h3>
                                <div>Confidence: <strong>{(confidence * 100):.2f}%</strong></div>
                                <div class="confidence-bar">
                                    <div class="confidence-fill" style="width: {confidence * 100}%"></div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Show probabilities for all classes
                            st.write("\n**Class Probabilities:**")
                            for i, prob in enumerate(predictions):
                                class_name = class_names.get(i, 'Unknown')
                                st.write(f"- {class_name.capitalize()}: {prob*100:.2f}%")
                                st.progress(float(prob))
        
        with tab2:
            st.write("Use your webcam to classify metal objects in real-time")
            
            if st.button("Start Webcam" if not st.session_state.camera_active else "Stop Webcam"):
                st.session_state.camera_active = not st.session_state.camera_active
            
            if st.session_state.camera_active:
                camera = cv2.VideoCapture(0)
                FRAME_WINDOW = st.image([])
                
                while st.session_state.camera_active:
                    ret, frame = camera.read()
                    if not ret:
                        st.error("Failed to capture frame from webcam")
                        break
                    
                    # Convert the frame from BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Display the frame
                    FRAME_WINDOW.image(frame_rgb, channels="RGB")
                    
                    # Add a small delay to reduce CPU usage
                    time.sleep(0.1)
                
                # Release the camera when done
                if 'camera' in locals():
                    camera.release()
                    cv2.destroyAllWindows()
    
    # Add some space at the bottom
    st.markdown("""
    <div style="margin-top: 5rem;">
        <p style="text-align: center; color: #666;">
            Metal Classification System - Built with TensorFlow Lite and Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
