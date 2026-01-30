import numpy as np

class FixedTimeController:
    """Fixed-time traffic signal controller"""
    
    def __init__(self, cycle_length: int = 60):
        """
        Args:
            cycle_length: Total cycle length in seconds
        """
        self.cycle_length = cycle_length
        self.phase_duration = cycle_length // 2  
        self.current_time = 0
        self.current_phase = 0
    
    def reset(self):
        """Reset controller"""
        self.current_time = 0
        self.current_phase = 0
    
    def get_action(self, state: np.ndarray = None) -> int:
        """
        Get action (state is ignored in fixed-time)
        
        Args:
            state: Environment state (ignored)
        
        Returns:
            Action (0 or 1)
        """
        phase = (self.current_time // self.phase_duration) % 2
        self.current_time += 1
        
        if self.current_time >= self.cycle_length:
            self.current_time = 0
        
        return phase
    
    def __str__(self):
        return f"FixedTimeController(cycle={self.cycle_length}s)"


class AdaptiveFixedTimeController:
    """Fixed-time controller with time-of-day adaptation"""
    
    def __init__(self):
        self.current_time = 0
        self.time_of_day = 7.0  
        
        self.schedules = {
            'rush_hour': {'cycle': 90, 'ns_ratio': 0.6},  
            'normal': {'cycle': 60, 'ns_ratio': 0.5},    
            'light': {'cycle': 45, 'ns_ratio': 0.5}      
        }
    
    def reset(self):
        self.current_time = 0
        self.time_of_day = 7.0
    
    def get_action(self, state: np.ndarray = None) -> int:
        self.time_of_day += 1.0 / 3600  
        if self.time_of_day >= 24:
            self.time_of_day = 0
        
        if 7 <= self.time_of_day < 9 or 17 <= self.time_of_day < 19:
            schedule = self.schedules['rush_hour']
        elif 22 <= self.time_of_day or self.time_of_day < 6:
            schedule = self.schedules['light']
        else:
            schedule = self.schedules['normal']
        
        cycle_length = schedule['cycle']
        ns_duration = int(cycle_length * schedule['ns_ratio'])
        ew_duration = cycle_length - ns_duration
        
        time_in_cycle = self.current_time % cycle_length
        
        if time_in_cycle < ns_duration:
            phase = 0  
        else:
            phase = 1  
        
        self.current_time += 1
        
        return phase
    
    def __str__(self):
        return "AdaptiveFixedTimeController"