import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
import kagglehub

# Load environment variables from .env file
load_dotenv()

# Set Kaggle API credentials if available in environment
if os.getenv("KAGGLE_API_TOKEN"):
    os.environ["KAGGLE_API_TOKEN"] = os.getenv("KAGGLE_API_TOKEN")
if os.getenv("KAGGLE_KEY"):
    os.environ["KAGGLE_KEY"] = os.getenv("KAGGLE_KEY")
if os.getenv("KAGGLE_USERNAME"):
    os.environ["KAGGLE_USERNAME"] = os.getenv("KAGGLE_USERNAME")

DATASET_NAME = "likhon148/animal-data"
TARGET_DIR = Path("data/raw")

def download_and_setup_dataset():
    print(f"=== Starting Download for Dataset: {DATASET_NAME} ===")
    
    # Download dataset using kagglehub
    download_path = kagglehub.dataset_download(DATASET_NAME)
    print(f"[+] Downloaded to cache path: {download_path}")
    
    download_path = Path(download_path)
    
    # Destination directory inside the project
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    
    # Locate dataset contents (look for animal_data or copy root contents)
    source_dir = download_path / "animal_data" if (download_path / "animal_data").exists() else download_path
    
    print(f"[+] Copying dataset files to local project directory: {TARGET_DIR} ...")
    
    # Copy files/folders to project data/raw directory
    for item in source_dir.iterdir():
        dest = TARGET_DIR / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
            
    print("[+] Dataset copied successfully!\n")
    
    # Summary of dataset
    print("=== Dataset Summary ===")
    total_images = 0
    categories = [d for d in TARGET_DIR.iterdir() if d.is_dir()]
    
    for category in sorted(categories, key=lambda c: c.name):
        image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        images = [f for f in category.iterdir() if f.suffix.lower() in image_extensions]
        count = len(images)
        total_images += count
        print(f" - {category.name:15s}: {count:5d} images")
        
    print("-" * 35)
    print(f" Total Categories: {len(categories)}")
    print(f" Total Images:     {total_images}")
    print(f" Saved in:         {TARGET_DIR.resolve()}\n")

if __name__ == "__main__":
    download_and_setup_dataset()
