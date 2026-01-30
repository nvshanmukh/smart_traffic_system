import numpy as np
from typing import List, Tuple
from src.computer_vision.detector import VehicleDetector
from src.computer_vision.feature_extractor import TrafficFeatureExtractor
from src.computer_vision.synthetic_generator import SyntheticTrafficImageGenerator
from src.environment.traffic_env import TrafficIntersectionEnv

class CVEnvironmentBridge:
    """Bridge between CV module and RL environment"""
    
    def __init__(self):
        self.detector = VehicleDetector()
        self.feature_extractors = [
            TrafficFeatureExtractor(lane_roi=None) for _ in range(4)
        ]
        self.image_generator = SyntheticTrafficImageGenerator()
    
    def generate_images_from_state(self, vehicle_queues: np.ndarray) -> List[np.ndarray]:
        """
        Generate synthetic images based on vehicle queue state
        
        Args:
            vehicle_queues: Array of vehicle counts [N, S, E, W]
        
        Returns:
            List of 4 lane images
        """
        images = []
        
        for count in vehicle_queues:
            img = self.image_generator.generate_lane_image(
                int(count), 
                lane_direction='vertical'
            )
            images.append(img)
        
        return images
    
    def extract_cv_features(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract CV features from lane images
        
        Args:
            images: List of 4 lane images
        
        Returns:
            Feature vector for RL agent (8 dims: 4 counts + 4 densities)
        """
        features = []
        
        for i, image in enumerate(images):
            detections = self.detector.detect(image)
            
            lane_features = self.feature_extractors[i].extract_features(
                detections, image.shape
            )
            
            normalized = self.feature_extractors[i].normalize_features(lane_features)
            features.append(normalized[:2])  
        
        features_flat = np.concatenate(features)
        
        return features_flat.astype(np.float32)
    
    def cv_to_env_state(self, images: List[np.ndarray], 
                    current_phase: int, time_in_phase: float) -> np.ndarray:
        """
        Convert CV observations to environment state
        
        Args:
            images: List of 4 lane images
            current_phase: Current traffic light phase (0 or 1)
            time_in_phase: Time spent in current phase
        
        Returns:
            State vector for RL (10 dims)
        """
        cv_features = self.extract_cv_features(images)
        
        phase_one_hot = np.array([1, 0] if current_phase == 0 else [0, 1])
        
        state = np.concatenate([cv_features, phase_one_hot])
        
        return state.astype(np.float32)

class CVAugmentedEnvironment(TrafficIntersectionEnv):
    """Traffic environment augmented with CV processing"""
    
    def __init__(self, config: dict = None, use_cv: bool = True):
        
        self.use_cv = use_cv
        
        if self.use_cv:
            self.cv_bridge = CVEnvironmentBridge()

        super().__init__(config)    
    
    def _get_observation(self) -> np.ndarray:
        """Override to use CV-based observation"""
        if not self.use_cv:
            return super()._get_observation()
        
        images = self.cv_bridge.generate_images_from_state(self.vehicle_queues)
        
        obs = self.cv_bridge.cv_to_env_state(
            images, 
            self.current_phase, 
            self.time_in_phase / self.max_green_time
        )
        
        return obs