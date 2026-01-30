from ultralytics import YOLO
import os

def download_yolo():
    print("Downloading YOLOv8 nano model...")
    
    try:
        model = YOLO('yolov8n.pt')
        
        print("Model downloaded successfully!")
        print(f"Model location: {os.path.abspath('.')}")
        
        print("\nTesting model...")
        import numpy as np
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(test_image, verbose=False)
        print("Model test successful!")
        
    except Exception as e:
        print(f"Error downloading model: {e}")
        return False
    
    return True

if __name__ == '__main__':
    download_yolo()