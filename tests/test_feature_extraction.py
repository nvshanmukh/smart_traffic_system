import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.computer_vision.detector import VehicleDetector
from src.computer_vision.feature_extractor import TrafficFeatureExtractor
from src.computer_vision.synthetic_generator import SyntheticTrafficImageGenerator
import numpy as np
import matplotlib.pyplot as plt

def test_feature_extraction():
    """Test feature extraction"""
    print("Testing Feature Extraction...\n")
    
    generator = SyntheticTrafficImageGenerator()
    vehicle_counts = [3, 8, 15, 20]
    
    detector = VehicleDetector()
    extractor = TrafficFeatureExtractor()
    
    all_features = []
    
    for count in vehicle_counts:
        img = generator.generate_lane_image(count, 'vertical')
        detections = detector.detect(img)
        features = extractor.extract_features(detections, img.shape)
        all_features.append(features)
        
        print(f"Vehicle Count: {count}")
        print(f"  Detected: {features['vehicle_count']}")
        print(f"  Density: {features['density']:.4f}")
        print(f"  Occupancy: {features['occupancy_ratio']:.4f}")
        print(f"  Queue Length: {features['queue_length']}")
        print(f"  Congestion: {features['congestion_level']:.4f}")
        print()
    
    print("Testing feature normalization...")
    for i, features in enumerate(all_features):
        normalized = extractor.normalize_features(features)
        print(f"Scenario {i+1} normalized: {normalized}")
    
    plt.figure(figsize=(12, 8))
    
    metrics = ['vehicle_count', 'density', 'occupancy_ratio', 'congestion_level']
    
    for idx, metric in enumerate(metrics, 1):
        plt.subplot(2, 2, idx)
        values = [f[metric] for f in all_features]
        plt.bar(range(len(values)), values)
        plt.title(metric.replace('_', ' ').title())
        plt.xlabel('Scenario')
        plt.ylabel('Value')
        plt.xticks(range(len(values)), vehicle_counts)
    
    plt.tight_layout()
    os.makedirs('results\\figures', exist_ok=True)
    plt.savefig('results\\figures\\feature_analysis.png', dpi=150)
    print("\n Feature analysis saved to results\\figures\\feature_analysis.png")
    plt.show()

def test_roi_extraction():
    """Test ROI-based feature extraction"""
    print("\nTesting ROI-based extraction...\n")
    
    generator = SyntheticTrafficImageGenerator()
    img = generator.generate_intersection_image([8, 8, 8, 8])
    
    detector = VehicleDetector()
    all_detections = detector.detect(img)
    
    print(f"Total detections in image: {len(all_detections)}")
    
    img_h, img_w = img.shape[:2]
    center = img_w // 2
    road_width = 120
    
    rois = {
        'North': (center + 10, 0, center + road_width, center - road_width),
        'South': (center - road_width, center + road_width, center - 10, img_h),
        'East': (center + road_width, center + 10, img_w, center + road_width),
        'West': (0, center - road_width, center - road_width, center - 10)
    }
    
    for direction, roi in rois.items():
        extractor = TrafficFeatureExtractor(lane_roi=roi)
        features = extractor.extract_features(all_detections, img.shape)
        print(f"{direction:8s}: {features['vehicle_count']} vehicles, "
            f"density={features['density']:.2f}")
    
    print("\n ROI-based extraction test completed")

if __name__ == '__main__':
    test_feature_extraction()
    test_roi_extraction()