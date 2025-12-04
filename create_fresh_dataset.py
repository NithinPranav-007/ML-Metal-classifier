import os
import shutil
from pathlib import Path
import numpy as np
from PIL import Image

def create_sample_image(output_path, color, size=(128, 128)):
    """Create a solid color image with the given color"""
    img = Image.new('RGB', size, color=color)
    img.save(output_path)

def create_dataset(output_dir):
    """Create a new dataset with sample images"""
    # Define classes and their corresponding colors (RGB)
    classes = {
        'copper': (184, 115, 51),     # Copper color
        'aluminum': (210, 215, 215),  # Aluminum color
        'steel': (160, 160, 160),     # Steel color
        'brass': (181, 166, 66)       # Brass color
    }
    
    samples_per_class = 10
    
    print(f"Creating new dataset in {output_dir}...")
    
    # Create the output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample images for each class
    for class_name, color in classes.items():
        class_dir = output_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        print(f"Creating {samples_per_class} {class_name} samples...")
        for i in range(samples_per_class):
            # Add some variation to the color
            variation = np.random.randint(-20, 20, 3)
            varied_color = tuple(np.clip(np.array(color) + variation, 0, 255).astype(int))
            
            # Create and save the image
            img_path = class_dir / f"{class_name}_{i:02d}.jpg"
            create_sample_image(img_path, varied_color)
    
    print("\nDataset created successfully!")
    print("\nDataset structure:")
    verify_dataset(output_dir)

def verify_dataset(dataset_dir):
    """Verify the dataset structure and contents"""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        print(f"Error: Dataset directory not found: {dataset_dir}")
        return False
    
    # Check for class subdirectories
    class_dirs = [d for d in dataset_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        print(f"Error: No class directories found in {dataset_dir}")
        return False
    
    print(f"\nFound {len(class_dirs)} classes:")
    for class_dir in class_dirs:
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
        print(f"- {class_dir.name}: {len(images)} images")
        
        if not images:
            print(f"  Warning: No images found in {class_dir}")
    
    return True

if __name__ == "__main__":
    # Create dataset in a temporary location first
    temp_dir = Path("temp_dataset")
    create_dataset(temp_dir)
    
    print("\nTo use this dataset, please manually copy the contents to the 'dataset' directory.")
    print(f"Source: {temp_dir.absolute()}")
    print("Destination: dataset/")
