import sys
import os

sys.path.insert(0, os.path.abspath('.'))

from src.environment.traffic_env import TrafficIntersectionEnv
import numpy as np

def test_environment():
    """Test basic environment functionality"""
    print("Testing Traffic Environment on Windows...\n")
    
    env = TrafficIntersectionEnv()
    
    obs, info = env.reset()
    print(f"✓ Reset successful")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Observation: {obs}")
    
    print("\nTesting random actions for 100 steps...")
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % 20 == 0:
            print(f"  Step {step}: Reward={reward:.2f}, "
                f"Total Vehicles={info['total_vehicles']:.0f}")
        
        if terminated or truncated:
            print(f"  Episode ended at step {step}")
            break
    
    print("\n✓ Environment test passed!")
    
    print("\nRunning full episode...")
    obs, _ = env.reset()
    total_reward = 0
    done = False
    step_count = 0
    
    while not done and step_count < 500:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step_count += 1
    
    print(f"✓ Episode completed")
    print(f"  Steps: {step_count}")
    print(f"  Total Reward: {total_reward:.2f}")
    print(f"  Vehicles Served: {info['vehicles_served']}")
    print(f"  Avg Wait Time: {info['avg_wait_time']:.2f}s")

if __name__ == '__main__':
    test_environment()