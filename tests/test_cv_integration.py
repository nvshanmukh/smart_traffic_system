import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.integration.cv_env_bridge import CVEnvironmentBridge, CVAugmentedEnvironment
import numpy as np
import time

def test_cv_bridge():
    """Test CV-Environment bridge"""
    print("Testing CV-Environment Bridge...\n")
    
    bridge = CVEnvironmentBridge()
    
    vehicle_queues = np.array([5.0, 8.0, 3.0, 12.0])
    
    print("Step 1: Generate images from queue state")
    images = bridge.generate_images_from_state(vehicle_queues)
    print(f"✓ Generated {len(images)} images")
    print(f"  Image shape: {images[0].shape}")
    
    print("\nStep 2: Extract CV features")
    start_time = time.time()
    features = bridge.extract_cv_features(images)
    elapsed = time.time() - start_time
    print(f"✓ Extracted features: {features.shape}")
    print(f"  Features: {features}")
    print(f"  Time taken: {elapsed:.4f}s")
    
    print("\nStep 3: Create full state vector")
    current_phase = 0
    time_in_phase = 15.0
    state = bridge.cv_to_env_state(images, current_phase, time_in_phase)
    print(f"✓ State shape: {state.shape}")
    print(f"  State: {state}")
    
    print("\n✓ CV Bridge test passed!")

def test_cv_augmented_env():
    """Test CV-augmented environment"""
    print("\nTesting CV-Augmented Environment...\n")
    
    config = {
        'num_lanes': 4,
        'max_vehicles_per_lane': 50,
        'min_green_time': 10,
        'max_green_time': 60,
    }
    
    print("Testing with CV enabled...")
    env_cv = CVAugmentedEnvironment(config, use_cv=True)
    
    obs_cv, _ = env_cv.reset()
    print(f"✓ CV-based observation: {obs_cv.shape}")
    print(f"  Observation: {obs_cv}")
    
    print("\nRunning 10 steps with CV...")
    for step in range(10):
        action = env_cv.action_space.sample()
        obs, reward, done, truncated, info = env_cv.step(action)
        
        if step % 3 == 0:
            print(f"  Step {step}: Vehicles={info['total_vehicles']:.0f}, "
                f"Reward={reward:.2f}")
    
    print("\n✓ CV-Augmented environment test passed!")
    
    print("\nComparing CV vs standard environment...")
    env_standard = CVAugmentedEnvironment(config, use_cv=False)
    
    start_cv = time.time()
    for _ in range(100):
        env_cv._get_observation()
    time_cv = time.time() - start_cv
    
    start_std = time.time()
    for _ in range(100):
        env_standard._get_observation()
    time_std = time.time() - start_std
    
    print(f"  Standard observation time (100 iterations): {time_std:.4f}s")
    print(f"  CV observation time (100 iterations): {time_cv:.4f}s")
    print(f"  Overhead: {(time_cv - time_std):.4f}s")

def test_episode_with_cv():
    """Run full episode with CV"""
    print("\nRunning full episode with CV...\n")
    
    env = CVAugmentedEnvironment(use_cv=True)
    obs, _ = env.reset()
    
    total_reward = 0
    done = False
    step_count = 0
    
    while not done and step_count < 200:
        vehicle_counts = obs[:8:2]  
        ns_total = vehicle_counts[0] + vehicle_counts[1]
        ew_total = vehicle_counts[2] + vehicle_counts[3]
        
        action = 0 if ns_total > ew_total else 1
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step_count += 1
        
        if step_count % 50 == 0:
            print(f"  Step {step_count}: Reward={reward:.2f}, "
                f"Total vehicles={info['total_vehicles']:.0f}")
    
    print(f"\n✓ Episode completed")
    print(f"  Total steps: {step_count}")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Vehicles served: {info['vehicles_served']}")
    print(f"  Avg wait time: {info['avg_wait_time']:.2f}s")

if __name__ == '__main__':
    test_cv_bridge()
    test_cv_augmented_env()
    test_episode_with_cv()