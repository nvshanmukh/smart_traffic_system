import cv2
import numpy as np
from typing import List, Tuple
import random

class SyntheticTrafficImageGenerator:
    """Generate synthetic traffic images for testing"""
    
    def __init__(self, image_size: Tuple[int, int] = (640, 640)):
        self.image_size = image_size
        self.vehicle_colors = [
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 128, 128), # Gray
            (255, 128, 0),  # Orange
        ]
    
    def generate_lane_image(self, num_vehicles: int, 
                        lane_direction: str = 'vertical') -> np.ndarray:
        """
        Generate synthetic lane image with vehicles
        
        Args:
            num_vehicles: Number of vehicles to place
            lane_direction: 'vertical' or 'horizontal'
        
        Returns:
            Generated image
        """
        img = np.ones((self.image_size[0], self.image_size[1], 3), 
                     dtype=np.uint8) * 128
        
        if lane_direction == 'vertical':
            road_x1 = self.image_size[1] // 2 - 80
            road_x2 = self.image_size[1] // 2 + 80
            cv2.rectangle(img, (road_x1, 0), (road_x2, self.image_size[0]), 
                        (80, 80, 80), -1)
            
            dash_length = 20
            gap_length = 20
            y = 0
            while y < self.image_size[0]:
                cv2.line(img, (self.image_size[1] // 2, y), 
                        (self.image_size[1] // 2, y + dash_length),
                        (255, 255, 255), 2, cv2.LINE_AA)
                y += dash_length + gap_length
        else:
            road_y1 = self.image_size[0] // 2 - 80
            road_y2 = self.image_size[0] // 2 + 80
            cv2.rectangle(img, (0, road_y1), (self.image_size[1], road_y2), 
                        (80, 80, 80), -1)
            
            dash_length = 20
            gap_length = 20
            x = 0
            while x < self.image_size[1]:
                cv2.line(img, (x, self.image_size[0] // 2), 
                        (x + dash_length, self.image_size[0] // 2),
                        (255, 255, 255), 2, cv2.LINE_AA)
                x += dash_length + gap_length
        
        vehicles = self._generate_vehicle_positions(num_vehicles, lane_direction)
        
        for vehicle in vehicles:
            self._draw_vehicle(img, vehicle, lane_direction)
        
        return img
    
    def _generate_vehicle_positions(self, num_vehicles: int, 
                                lane_direction: str) -> List[Tuple]:
        """Generate non-overlapping vehicle positions"""
        vehicles = []
        vehicle_width = 40
        vehicle_height = 60
        
        if lane_direction == 'vertical':
            lane_center = self.image_size[1] // 2
            
            if num_vehicles > 0:
                spacing = self.image_size[0] // (num_vehicles + 1)
                
                for i in range(num_vehicles):
                    y = spacing * (i + 1) - vehicle_height // 2
                    x = lane_center - vehicle_width // 2
                    x_offset = random.randint(-15, 15)
                    y_offset = random.randint(-10, 10)
                    vehicles.append((x + x_offset, y + y_offset, 
                                vehicle_width, vehicle_height))
        
        else:
            lane_center = self.image_size[0] // 2
            
            if num_vehicles > 0:
                spacing = self.image_size[1] // (num_vehicles + 1)
                
                for i in range(num_vehicles):
                    x = spacing * (i + 1) - vehicle_width // 2
                    y = lane_center - vehicle_height // 2
                    x_offset = random.randint(-10, 10)
                    y_offset = random.randint(-15, 15)
                    vehicles.append((x + x_offset, y + y_offset, 
                                vehicle_width, vehicle_height))
        
        return vehicles
    
    def _draw_vehicle(self, img: np.ndarray, vehicle: Tuple, 
                    orientation: str):
        """Draw a single vehicle"""
        x, y, w, h = vehicle
        color = random.choice(self.vehicle_colors)
        
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 2)
        
        window_color = (200, 200, 200)
        if orientation == 'vertical':
            cv2.rectangle(img, (x + 5, y + 5), (x + w - 5, y + 15), 
                        window_color, -1)
            cv2.rectangle(img, (x + 5, y + h - 15), (x + w - 5, y + h - 5), 
                        window_color, -1)
        else:
            cv2.rectangle(img, (x + 5, y + 5), (x + 15, y + h - 5), 
                        window_color, -1)
            cv2.rectangle(img, (x + w - 15, y + 5), (x + w - 5, y + h - 5), 
                        window_color, -1)
    
    def generate_intersection_image(self, vehicle_counts: List[int]) -> np.ndarray:
        """
        Generate 4-way intersection image
        
        Args:
            vehicle_counts: [N, S, E, W] vehicle counts
        
        Returns:
            Generated image (800x800)
        """
        img_size = 800
        img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 128
        
        road_width = 120
        center = img_size // 2
        
        cv2.rectangle(img, (0, center - road_width), 
                    (img_size, center + road_width), (80, 80, 80), -1)
        
        cv2.rectangle(img, (center - road_width, 0), 
                    (center + road_width, img_size), (80, 80, 80), -1)
        
        cv2.rectangle(img, (center - road_width, center - road_width),
                    (center + road_width, center + road_width), 
                    (60, 60, 60), -1)
        
        self._draw_dashed_line(img, (center, 0), (center, center - road_width), 
                            (255, 255, 255), 2, 15, 15)
        self._draw_dashed_line(img, (center, center + road_width), 
                            (center, img_size), (255, 255, 255), 2, 15, 15)
        self._draw_dashed_line(img, (0, center), (center - road_width, center), 
                            (255, 255, 255), 2, 15, 15)
        self._draw_dashed_line(img, (center + road_width, center), 
                            (img_size, center), (255, 255, 255), 2, 15, 15)
        
        for i in range(min(vehicle_counts[0], 10)):
            x = center + 20
            y = 50 + i * 65
            self._draw_vehicle_simple(img, x, y, 35, 50)
        
        for i in range(min(vehicle_counts[1], 10)):
            x = center - 55
            y = img_size - 50 - i * 65
            self._draw_vehicle_simple(img, x, y, 35, 50)
        
        for i in range(min(vehicle_counts[2], 10)):
            x = img_size - 50 - i * 65
            y = center + 20
            self._draw_vehicle_simple(img, x, y, 50, 35)
        
        for i in range(min(vehicle_counts[3], 10)):
            x = 50 + i * 65
            y = center - 55
            self._draw_vehicle_simple(img, x, y, 50, 35)
        
        return img
    
    def _draw_dashed_line(self, img, pt1, pt2, color, thickness, dash_length, gap_length):
        """Draw a dashed line"""
        x1, y1 = pt1
        x2, y2 = pt2
        
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length == 0:
            return
        
        dx /= length
        dy /= length
        
        current_length = 0
        while current_length < length:
            start_x = int(x1 + dx * current_length)
            start_y = int(y1 + dy * current_length)
            
            end_length = min(current_length + dash_length, length)
            end_x = int(x1 + dx * end_length)
            end_y = int(y1 + dy * end_length)
            
            cv2.line(img, (start_x, start_y), (end_x, end_y), 
                    color, thickness, cv2.LINE_AA)
            
            current_length += dash_length + gap_length
    
    def _draw_vehicle_simple(self, img: np.ndarray, x: int, y: int, 
                            w: int, h: int):
        """Draw a simple vehicle"""
        color = random.choice(self.vehicle_colors)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 2)
        
        
        window_color = (200, 200, 200)
        if w > h: 
            cv2.rectangle(img, (x + 5, y + 5), (x + 15, y + h - 5), 
                        window_color, -1)
        else:  
            cv2.rectangle(img, (x + 5, y + 5), (x + w - 5, y + 15), 
                        window_color, -1)