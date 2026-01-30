import numpy as np

class ActuatedController:
    
    def __init__(self, min_green: int = 10, max_green: int = 60, 
                extension_time: int = 3):
        """
        Args:
            min_green: Minimum green time
            max_green: Maximum green time
            extension_time: Time to extend green when vehicles detected
        """
        self.min_green = min_green
        self.max_green = max_green
        self.extension_time = extension_time
        
        self.current_phase = 0
        self.time_in_phase = 0
        self.last_state = None
    
    def reset(self):
        """Reset controller"""
        self.current_phase = 0
        self.time_in_phase = 0
        self.last_state = None
    
    def get_action(self, state: np.ndarray) -> int:
        """
        Get action based on traffic state
        
        Args:
            state: [N_vehicles, S_vehicles, E_vehicles, W_vehicles, 
                N_density, S_density, E_density, W_density, phase_0, phase_1]
        
        Returns:
            Action (0 or 1)
        """
        self.time_in_phase += 1
        
        vehicle_counts = state[:4] * 50  
        
        if self.current_phase == 0:
            current_vehicles = vehicle_counts[0] + vehicle_counts[1]  # NS
            waiting_vehicles = vehicle_counts[2] + vehicle_counts[3]  # EW
        else:
            current_vehicles = vehicle_counts[2] + vehicle_counts[3]  # EW
            waiting_vehicles = vehicle_counts[0] + vehicle_counts[1]  # NS
        
        should_switch = False
        
        if self.time_in_phase < self.min_green:
            action = self.current_phase
        
        elif self.time_in_phase >= self.max_green:
            should_switch = True
        
        elif waiting_vehicles > current_vehicles * 1.5:  
            if self.time_in_phase >= self.min_green:
                should_switch = True
        
        elif current_vehicles < 2 and waiting_vehicles > 5:
            if self.time_in_phase >= self.min_green:
                should_switch = True
        
        if should_switch:
            self.current_phase = 1 - self.current_phase
            self.time_in_phase = 0
        
        action = self.current_phase
        self.last_state = state
        
        return action
    
    def __str__(self):
        return f"ActuatedController(min={self.min_green}s, max={self.max_green}s)"


class MaxPressureController:
    """Max-pressure algorithm controller"""
    
    def __init__(self, min_green: int = 10):
        self.min_green = min_green
        self.current_phase = 0
        self.time_in_phase = 0
    
    def reset(self):
        self.current_phase = 0
        self.time_in_phase = 0
    
    def get_action(self, state: np.ndarray) -> int:
        """
        Select phase with maximum pressure (queue difference)
        """
        self.time_in_phase += 1
        
        vehicle_counts = state[:4] * 50
        
        ns_pressure = (vehicle_counts[0] + vehicle_counts[1]) - \
                    (vehicle_counts[2] + vehicle_counts[3])
        ew_pressure = (vehicle_counts[2] + vehicle_counts[3]) - \
                    (vehicle_counts[0] + vehicle_counts[1])
        
        if self.time_in_phase < self.min_green:
            action = self.current_phase
        else:
            if ns_pressure > ew_pressure:
                action = 0  
            else:
                action = 1 
            
            if action != self.current_phase:
                self.time_in_phase = 0
            
            self.current_phase = action
        
        return action
    
    def __str__(self):
        return "MaxPressureController"