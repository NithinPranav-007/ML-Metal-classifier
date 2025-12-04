import os
import shutil
from pathlib import Path

# Remove existing dataset directory if it exists
dataset_dir = Path('dataset')
if dataset_dir.exists():
    shutil.rmtree(dataset_dir)

# Create new dataset directory structure
classes = ['copper', 'aluminum', 'steel', 'brass']
samples_per_class = 10

print("Creating new dataset directory structure...")
for class_name in classes:
    class_dir = dataset_dir / class_name
    class_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating {samples_per_class} sample images for {class_name}...")
    for i in range(samples_per_class):
        # Create an empty file as a placeholder
        (class_dir / f"{class_name}_{i:02d}.jpg").touch()

# Verify the structure
print("\nVerifying dataset structure...")
for class_name in classes:
    class_dir = dataset_dir / class_name
    files = list(class_dir.glob('*'))
    print(f"{class_name}: {len(files)} files")

print("\nDataset structure created successfully!")
