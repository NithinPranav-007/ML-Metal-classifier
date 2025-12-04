import os
import argparse
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
from utils.data_loader import prepare_single_image, prepare_webcam_frame

def load_tflite_model(model_path):
    """Load the TFLite model and allocate tensors."""
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    # Get input and output tensors
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    return interpreter, input_details, output_details

def predict_image(interpreter, input_details, output_details, image):
    """Run inference on a single image."""
    # Set the tensor to point to the input data
    interpreter.set_tensor(input_details[0]['index'], image)
    
    # Run inference
    interpreter.invoke()
    
    # Get the output tensor
    predictions = interpreter.get_tensor(output_details[0]['index'])
    
    return predictions[0]

def load_class_indices(model_dir):
    """Load the class indices from the saved file."""
    class_indices_path = os.path.join(model_dir, 'class_indices.npy')
    if not os.path.exists(class_indices_path):
        raise FileNotFoundError(f"Class indices file not found at {class_indices_path}")
    
    class_indices = np.load(class_indices_path, allow_pickle=True).item()
    # Reverse the dictionary to get class names from indices
    class_names = {v: k for k, v in class_indices.items()}
    
    return class_names

def process_webcam(model_path, class_names):
    """Process video stream from webcam in real-time."""
    # Load the TFLite model
    interpreter, input_details, output_details = load_tflite_model(model_path)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Press 'q' to quit")
    
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame")
            break
        
        # Prepare the frame for prediction
        input_data = prepare_webcam_frame(frame)
        
        # Make prediction
        predictions = predict_image(interpreter, input_details, output_details, input_data)
        
        # Get the predicted class and confidence
        predicted_class_idx = np.argmax(predictions)
        confidence = predictions[predicted_class_idx] * 100
        class_name = class_names.get(predicted_class_idx, 'Unknown')
        
        # Display the prediction on the frame
        label = f"{class_name}: {confidence:.1f}%"
        cv2.putText(
            frame, 
            label, 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.8, 
            (0, 255, 0), 
            2
        )
        
        # Display the frame
        cv2.imshow('Metal Classifier', frame)
        
        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release the webcam and close windows
    cap.release()
    cv2.destroyAllWindows()

def process_single_image(model_path, image_path, class_names):
    """Process a single image file."""
    # Load the TFLite model
    interpreter, input_details, output_details = load_tflite_model(model_path)
    
    # Prepare the image
    try:
        input_data = prepare_single_image(image_path)
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Make prediction
    predictions = predict_image(interpreter, input_details, output_details, input_data)
    
    # Get the predicted class and confidence
    predicted_class_idx = np.argmax(predictions)
    confidence = predictions[predicted_class_idx] * 100
    class_name = class_names.get(predicted_class_idx, 'Unknown')
    
    # Print the result
    print(f"\nPrediction Result:")
    print("-" * 30)
    print(f"Metal detected: {class_name}")
    print(f"Confidence: {confidence:.2f}%")
    print("\nClass Probabilities:")
    for i, prob in enumerate(predictions):
        print(f"  {class_names.get(i, 'Unknown')}: {prob*100:.2f}%")
    
    # Display the image if possible
    try:
        img = Image.open(image_path)
        img.show(title=f"{class_name} ({confidence:.1f}%)")
    except Exception as e:
        print(f"Could not display image: {e}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Metal Classification Inference')
    parser.add_argument('--model', type=str, default='models/metal_classifier.tflite',
                        help='Path to the TFLite model')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to an image file for inference')
    parser.add_argument('--webcam', action='store_true',
                        help='Use webcam for real-time inference')
    
    args = parser.parse_args()
    
    # Check if either image or webcam is specified
    if not args.image and not args.webcam:
        print("Please specify either --image <path> or --webcam")
        return
    
    # Load class names
    model_dir = os.path.dirname(args.model) if os.path.dirname(args.model) else 'models'
    try:
        class_names = load_class_indices(model_dir)
    except Exception as e:
        print(f"Error loading class indices: {e}")
        return
    
    # Process the input
    if args.webcam:
        process_webcam(args.model, class_names)
    elif args.image:
        process_single_image(args.model, args.image, class_names)

if __name__ == "__main__":
    main()
