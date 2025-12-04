# create_test_dataset.py
import os
import shutil
from generate_sample_data import generate_sample_data

def create_test_dataset():
    # Generate sample data
    generate_sample_data()
    
    # Verify the dataset was created
    dataset_dir = 'dataset'
    if not os.path.exists(dataset_dir):
        print("Error: Failed to create dataset directory")
        return
    
    # Print the absolute path to the dataset
    print(f"Dataset created at: {os.path.abspath(dataset_dir)}")
    
    # List the contents of the dataset directory
    print("\nDataset contents:")
    for root, dirs, files in os.walk(dataset_dir):
        level = root.replace(dataset_dir, '').count(os.sep)
        indent = ' ' * 4 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 4 * (level + 1)
        for f in files[:5]:  # Show first 5 files in each directory
            print(f"{subindent}{f}")
        if len(files) > 5:
            print(f"{subindent}... and {len(files) - 5} more files")

if __name__ == "__main__":
    create_test_dataset()