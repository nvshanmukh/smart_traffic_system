from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Dict
import yaml
import os

class VehicleDetector:
    """Detect vehicles using YOLO"""
    
    def __init__(self, config_path: str = 'configs\\cv_config.yaml'):
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            print(f"Warning: Config file {config_path} not found. Using defaults.")
            config = self._default_config()
        
        self.model_path = config['detection']['model_path']
        self.confidence_threshold = config['detection']['confidence_threshold']
        self.vehicle_classes = config['detection']['vehicle_classes']
        
        print(f"Loading YOLO model from {self.model_path}...")
        try:
            self.model = YOLO(self.model_path)
            print("✓ Model loaded successfully!")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("Downloading model...")
            self.model = YOLO('yolov8n.pt')
            print("✓ Model downloaded and loaded!")
    
    def _default_config(self):
        """Default configuration"""
        return {
            'detection': {
                'model_path': 'yolov8n.pt',
                'confidence_threshold': 0.5,
                'vehicle_classes': [2, 3, 5, 7]  
            }
        }
    
    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        Detect vehicles in image
        
        Args:
            image: Input image (H, W, 3)
        
        Returns:
            List of detections
        """
        results = self.model(image, verbose=False)
        
        detections = []
        
        for r in results:
            boxes = r.boxes
            
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                if class_id in self.vehicle_classes and confidence >= self.confidence_threshold:
                    bbox = box.xyxy[0].cpu().numpy()
                    
                    detections.append({
                        'bbox': bbox,
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': self.model.names[class_id]
                    })
        
        return detections
    
    def detect_batch(self, images: List[np.ndarray]) -> List[List[Dict]]:
        """Detect vehicles in multiple images"""
        all_detections = []
        for image in images:
            detections = self.detect(image)
            all_detections.append(detections)
        return all_detections
    
    def draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw bounding boxes on image"""
        img_copy = image.copy()
        
        for det in detections:
            bbox = det['bbox'].astype(int)
            x1, y1, x2, y2 = bbox
            
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            
            cv2.rectangle(img_copy, (x1, y1 - text_height - 10), 
                        (x1 + text_width, y1), (0, 255, 0), -1)
            
            cv2.putText(img_copy, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return img_copy