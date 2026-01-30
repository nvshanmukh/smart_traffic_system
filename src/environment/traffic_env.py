import gymnasium as gym
import numpy as np
from typing import Tuple, Dict, List

class TrafficIntersectionEnv(gym.Env):
    """
    Custom Traffic Intersection Environment
    
    4-way intersection with North, South, East, West lanes
    State: vehicle counts, densities, current phase, time in phase
    Action: which phase to activate (0: NS green, 1: EW green)
    Reward: minimize waiting time, queue length, starvation
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(self, config: Dict = None):
        super().__init__()
        
        defaults = self._default_config()
        self.config = {**defaults, **(config or {})}
        
        self.num_lanes = self.config['num_lanes']
        self.max_vehicles_per_lane = self.config['max_vehicles_per_lane']
        self.min_green_time = self.config['min_green_time']
        self.max_green_time = self.config['max_green_time']
        self.yellow_duration = self.config['yellow_duration']
        
        self.observation_space = gym.spaces.Box(
            low=0.0, 
            high=1.0, 
            shape=(10,), 
            dtype=np.float32
        )
        
        self.action_space = gym.spaces.Discrete(2)
        
        self.reset()
    
    def _default_config(self) -> Dict:
        """Default configuration"""
        return {
            'num_lanes': 4,
            'max_vehicles_per_lane': 50,
            'min_green_time': 10,
            'max_green_time': 60,
            'yellow_duration': 3,
            'spawn_rates': [0.3, 0.3, 0.4, 0.4],
            'service_rate': 0.5,
        }
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self.vehicle_queues = np.random.randint(0, 5, size=4).astype(float)
        self.waiting_times = [[] for _ in range(4)]
        
        for lane in range(4):
            self.waiting_times[lane] = [0.0] * int(self.vehicle_queues[lane])
        
        self.current_phase = 0
        self.time_in_phase = 0
        self.total_time = 0
        
        self.vehicles_served = 0
        self.total_wait_time = 0
        self.phase_switches = 0
        
        return self._get_observation(), {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one time step"""
        dt = 1.0
        self.total_time += dt
        
        self._spawn_vehicles(dt)
        
        phase_changed = False
        if action != self.current_phase:
            if self.time_in_phase >= self.min_green_time:
                self.current_phase = action
                self.time_in_phase = 0
                self.phase_switches += 1
                phase_changed = True
        else:
            self.time_in_phase += dt
        
        if self.time_in_phase > self.max_green_time:
            self.current_phase = 1 - self.current_phase
            self.time_in_phase = 0
            self.phase_switches += 1
            phase_changed = True
        
        self._service_vehicles(dt)
        self._update_waiting_times(dt)
        
        reward = self._calculate_reward(phase_changed)
        
        terminated = self.total_time >= 3600
        truncated = False
        
        info = {
            'total_vehicles': np.sum(self.vehicle_queues),
            'vehicles_served': self.vehicles_served,
            'avg_wait_time': self._get_avg_wait_time(),
            'phase_switches': self.phase_switches,
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _spawn_vehicles(self, dt: float):
        """Spawn new vehicles based on spawn rates"""
        spawn_rates = self.config['spawn_rates']
        
        for lane in range(self.num_lanes):
            if np.random.random() < spawn_rates[lane] * dt:
                self.vehicle_queues[lane] += 1
                self.waiting_times[lane].append(0.0)
    
    def _service_vehicles(self, dt: float):
        """Service vehicles on green lanes"""
        if self.current_phase == 0:
            green_lanes = [0, 1]
        else:
            green_lanes = [2, 3]
        
        service_rate = self.config['service_rate']
        
        for lane in green_lanes:
            if self.vehicle_queues[lane] > 0:
                if np.random.random() < service_rate * dt:
                    self.vehicle_queues[lane] -= 1
                    self.vehicles_served += 1
                    
                    if self.waiting_times[lane]:
                        wait_time = self.waiting_times[lane].pop(0)
                        self.total_wait_time += wait_time
    
    def _update_waiting_times(self, dt: float):
        """Update waiting times for all vehicles"""
        for lane in range(self.num_lanes):
            for i in range(len(self.waiting_times[lane])):
                self.waiting_times[lane][i] += dt
    
    def _calculate_reward(self, phase_changed: bool) -> float:
        """Calculate reward based on current state"""
        total_wait = sum([sum(times) for times in self.waiting_times])
        wait_penalty = -0.1 * total_wait
        
        total_queue = np.sum(self.vehicle_queues)
        queue_penalty = -1.0 * total_queue
        
        throughput_bonus = 0.5 * (self.vehicles_served / max(self.total_time, 1))
        
        starvation_penalty = sum([100 if q > 30 else 0 for q in self.vehicle_queues])
        
        switch_penalty = -5.0 if phase_changed else 0.0
        
        reward = (wait_penalty + queue_penalty + throughput_bonus 
                - starvation_penalty + switch_penalty)
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        norm_queues = np.clip(
            self.vehicle_queues / self.max_vehicles_per_lane, 
            0, 1
        )
        
        densities = norm_queues
        
        phase_one_hot = np.array([1, 0] if self.current_phase == 0 else [0, 1])
        
        obs = np.concatenate([
            norm_queues,
            densities,
            phase_one_hot,
        ])
        
        return obs.astype(np.float32)
    
    def _get_avg_wait_time(self) -> float:
        """Calculate average waiting time"""
        all_wait_times = []
        for times in self.waiting_times:
            all_wait_times.extend(times)
        
        if all_wait_times:
            return np.mean(all_wait_times)
        return 0.0
    
    def render(self):
        """Render environment"""
        if self.total_time % 60 == 0:
            print(f"\n=== Time: {self.total_time}s ===")
            print(f"Queues: N={self.vehicle_queues[0]:.1f}, "
                f"S={self.vehicle_queues[1]:.1f}, "
                f"E={self.vehicle_queues[2]:.1f}, "
                f"W={self.vehicle_queues[3]:.1f}")
            print(f"Phase: {'NS' if self.current_phase == 0 else 'EW'} "
                f"(Time: {self.time_in_phase:.0f}s)")
            print(f"Served: {self.vehicles_served}, "
                f"Avg Wait: {self._get_avg_wait_time():.1f}s")