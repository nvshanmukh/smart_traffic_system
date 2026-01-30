import numpy as np
from typing import Dict, List, Tuple, Optional

class TrafficFeatureExtractor:
    """Extract traffic features from detections"""
    
    def __init__(self, lane_roi: Optional[Tuple[int, int, int, int]] = None):
        """
        Args:
            lane_roi: Region of interest (x1, y1, x2, y2) for the lane
        """
        self.lane_roi = lane_roi
    
    def extract_features(self, detections: List[Dict], 
                        image_shape: Tuple[int, int, int]) -> Dict:
        """
        Extract traffic features from detections
        
        Args:
            detections: List of vehicle detections
            image_shape: Shape of image (H, W, C)
        
        Returns:
            Dictionary of features
        """
        if self.lane_roi:
            detections = self._filter_by_roi(detections)
        
        vehicle_count = len(detections)
        
        total_area = 0
        for det in detections:
            bbox = det['bbox']
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            total_area += area
        
        if self.lane_roi:
            lane_area = ((self.lane_roi[2] - self.lane_roi[0]) * 
                        (self.lane_roi[3] - self.lane_roi[1]))
        else:
            lane_area = image_shape[0] * image_shape[1]
        
        occupancy_ratio = total_area / lane_area if lane_area > 0 else 0
        occupancy_ratio = min(occupancy_ratio, 1.0)
        
        queue_threshold = image_shape[0] * 0.4 
        queue_vehicles = sum([
            1 for det in detections
            if det['bbox'][1] > queue_threshold  
        ])
        
        density = vehicle_count / (lane_area / 10000) if lane_area > 0 else 0
        
        if detections:
            avg_vehicle_area = total_area / vehicle_count
        else:
            avg_vehicle_area = 0
        
        congestion_level = min(occupancy_ratio * 2, 1.0)
        
        if vehicle_count > 1:
            centers_y = [((det['bbox'][1] + det['bbox'][3]) / 2) for det in detections]
            position_variance = np.var(centers_y) / (image_shape[0] ** 2)
        else:
            position_variance = 0
        
        features = {
            'vehicle_count': vehicle_count,
            'total_area': total_area,
            'occupancy_ratio': occupancy_ratio,
            'queue_length': queue_vehicles,
            'density': density,
            'avg_vehicle_area': avg_vehicle_area,
            'congestion_level': congestion_level,
            'position_variance': position_variance
        }
        
        return features
    
    def _filter_by_roi(self, detections: List[Dict]) -> List[Dict]:
        """Filter detections within ROI"""
        x1_roi, y1_roi, x2_roi, y2_roi = self.lane_roi
        
        filtered = []
        for det in detections:
            bbox = det['bbox']
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            
            if (x1_roi <= center_x <= x2_roi and 
                y1_roi <= center_y <= y2_roi):
                filtered.append(det)
        
        return filtered
    
    def normalize_features(self, features: Dict, 
                        max_vehicles: int = 50) -> np.ndarray:
        """
        Normalize features to [0, 1] range for RL
        
        Args:
            features: Dictionary of features
            max_vehicles: Maximum expected vehicles for normalization
        
        Returns:
            Normalized feature vector (4 dimensions)
        """
        normalized = np.array([
            min(features['vehicle_count'] / max_vehicles, 1.0),
            min(features['density'] / 5.0, 1.0), 
            features['occupancy_ratio'],  
            min(features['queue_length'] / max_vehicles, 1.0),
        ])
        
        return normalized.astype(np.float32)
    
    def extract_features_batch(self, detections_batch: List[List[Dict]], 
                            image_shape: Tuple[int, int, int]) -> List[Dict]:
        """Extract features from batch of detections"""
        features_batch = []
        for detections in detections_batch:
            features = self.extract_features(detections, image_shape)
            features_batch.append(features)
        return features_batch