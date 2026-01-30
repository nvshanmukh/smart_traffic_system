import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.computer_vision.detector import VehicleDetector
from src.computer_vision.synthetic_generator import SyntheticTrafficImageGenerator
import cv2
import matplotlib.pyplot as plt
import numpy as np

def test_on_synthetic_image():
    """Test detection on synthetic image"""
    print("Testing Vehicle Detection on Synthetic Images...\n")
    
    generator = SyntheticTrafficImageGenerator()
    test_img = generator.generate_lane_image(num_vehicles=8, lane_direction='vertical')
    
    print(" Generated synthetic image")
    
    detector = VehicleDetector()
    
    print("Running detection...")
    detections = detector.detect(test_img)
    
    print(f" Detected {len(detections)} objects")
    
    for i, det in enumerate(detections):
        print(f"  Object {i+1}: {det['class_name']} "
            f"(confidence: {det['confidence']:.2f})")
    
    img_with_boxes = detector.draw_detections(test_img, detections)
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
    plt.title('Original Synthetic Image')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB))
    plt.title(f'Detections ({len(detections)} objects)')
    plt.axis('off')
    
    plt.tight_layout()
    
    os.makedirs('results\\figures', exist_ok=True)
    plt.savefig('results\\figures\\detection_test.png', dpi=150, bbox_inches='tight')
    print("\n✓ Results saved to results\\figures\\detection_test.png")
    plt.show()

def test_on_intersection():
    """Test detection on intersection image"""
    print("\nTesting on intersection image...\n")
    
    generator = SyntheticTrafficImageGenerator()
    vehicle_counts = [5, 8, 3, 10]  # N, S, E, W
    img = generator.generate_intersection_image(vehicle_counts)
    
    print(" Generated intersection image")
    
    detector = VehicleDetector()
    detections = detector.detect(img)
    
    print(f" Detected {len(detections)} vehicles")
    print(f"  Expected approximately: {sum(vehicle_counts)}")
    
    img_with_boxes = detector.draw_detections(img, detections)
    
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB))
    plt.title(f'Intersection Detection ({len(detections)} vehicles)')
    plt.axis('off')
    
    plt.savefig('results\\figures\\intersection_detection.png', dpi=150, bbox_inches='tight')
    print(" Results saved to results\\figures\\intersection_detection.png")
    plt.show()

def save_sample_images():
    """Generate and save sample images for dataset"""
    print("\nGenerating sample images for dataset...\n")
    
    generator = SyntheticTrafficImageGenerator()
    
    os.makedirs('data\\synthetic', exist_ok=True)
    
    scenarios = [
        ('low_traffic', 3),
        ('medium_traffic', 8),
        ('high_traffic', 15),
        ('very_high_traffic', 20)
    ]
    
    for name, count in scenarios:
        img = generator.generate_lane_image(count, 'vertical')
        cv2.imwrite(f'data\\synthetic\\{name}.png', img)
        print(f" Saved {name}.png")
    
    intersection_scenarios = [
        ('balanced', [5, 5, 5, 5]),
        ('ns_heavy', [10, 10, 3, 3]),
        ('ew_heavy', [3, 3, 10, 10]),
        ('random', [7, 4, 9, 5])
    ]
    
    for name, counts in intersection_scenarios:
        img = generator.generate_intersection_image(counts)
        cv2.imwrite(f'data\\synthetic\\intersection_{name}.png', img)
        print(f"Saved intersection_{name}.png")
    
    print("\n All sample images saved to data\\synthetic\\")

if __name__ == '__main__':
    test_on_synthetic_image()
    test_on_intersection()
    save_sample_images()