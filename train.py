import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from utils.data_loader import load_dataset

def create_model(input_shape=(128, 128, 3), num_classes=4):
    """
    Create a lightweight CNN model for metal classification
    
    Args:
        input_shape (tuple): Shape of input images (height, width, channels)
        num_classes (int): Number of output classes
        
    Returns:
        tf.keras.Model: Compiled model
    """
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(16, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Second Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Third Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Classification Head
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train():
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Configuration
    DATA_DIR = 'dataset'
    MODEL_DIR = 'models'
    IMG_SIZE = (128, 128)
    BATCH_SIZE = 32
    EPOCHS = 50
    
    # Create models directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load and preprocess the dataset
    print("Loading dataset...")
    train_generator, val_generator, class_indices = load_dataset(
        DATA_DIR, 
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    
    # Save class indices for inference
    np.save(os.path.join(MODEL_DIR, 'class_indices.npy'), class_indices)
    
    # Create and compile the model
    print("Creating model...")
    model = create_model(input_shape=(*IMG_SIZE, 3), num_classes=len(class_indices))
    
    # Print model summary
    model.summary()
    
    # Define callbacks
    checkpoint = callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, 'best_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train the model
    print("Training model...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stopping, reduce_lr],
        verbose=1
    )
    
    # Save the final model
    model.save(os.path.join(MODEL_DIR, 'final_model.h5'))
    
    # Plot training history
    plot_training_history(history)
    
    # Convert to TensorFlow Lite
    convert_to_tflite(model, MODEL_DIR)
    
def plot_training_history(history):
    """Plot training and validation accuracy/loss"""
    plt.figure(figsize=(12, 4))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Save the plot
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

def convert_to_tflite(keras_model, output_dir):
    """Convert the trained model to TensorFlow Lite format"""
    print("Converting to TensorFlow Lite...")
    
    # Convert the model
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    
    # Optimize for size and latency
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Convert the model
    tflite_model = converter.convert()
    
    # Save the model
    tflite_model_path = os.path.join(output_dir, 'metal_classifier.tflite')
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_model)
    
    # Print model size
    size_kb = os.path.getsize(tflite_model_path) / 1024
    print(f"Model size: {size_kb:.2f} KB")
    
    # Check if model size is within TinyML constraints
    if size_kb > 500:
        print("Warning: Model size exceeds 500KB TinyML constraint")
    else:
        print("Model size is within TinyML constraints")

if __name__ == "__main__":
    train()
