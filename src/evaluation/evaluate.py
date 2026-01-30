import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import torch
from tqdm import tqdm
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns

from src.environment.traffic_env import TrafficIntersectionEnv
from src.reinforcement_learning.dqn_agent import DQNAgent
from src.baselines.fixed_time_controller import FixedTimeController, AdaptiveFixedTimeController
from src.baselines.actuated_controller import ActuatedController, MaxPressureController

class Evaluator:
    """Evaluate different controllers"""
    
    def __init__(self, num_episodes: int = 100):
        self.num_episodes = num_episodes
        self.env = TrafficIntersectionEnv()
    
    def evaluate_controller(self, controller, controller_name: str) -> Dict:
        """Evaluate a single controller"""
        print(f"\nEvaluating {controller_name}...")
        
        metrics = {
            'rewards': [],
            'wait_times': [],
            'vehicles_served': [],
            'queue_lengths': [],
            'phase_switches': []
        }
        
        for episode in tqdm(range(self.num_episodes), desc=controller_name):
            state, _ = self.env.reset()
            
            if hasattr(controller, 'reset'):
                controller.reset()
            
            episode_reward = 0
            max_queue = 0
            done = False
            
            while not done:
                if hasattr(controller, 'select_action'):
                    action = controller.select_action(state, training=False)
                else:
                    action = controller.get_action(state)
                
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                max_queue = max(max_queue, info['total_vehicles'])
                
                state = next_state
            
            metrics['rewards'].append(episode_reward)
            metrics['wait_times'].append(info['avg_wait_time'])
            metrics['vehicles_served'].append(info['vehicles_served'])
            metrics['queue_lengths'].append(max_queue)
            metrics['phase_switches'].append(info['phase_switches'])
        
        stats = {
            'mean_reward': np.mean(metrics['rewards']),
            'std_reward': np.std(metrics['rewards']),
            'mean_wait_time': np.mean(metrics['wait_times']),
            'std_wait_time': np.std(metrics['wait_times']),
            'mean_vehicles_served': np.mean(metrics['vehicles_served']),
            'mean_queue_length': np.mean(metrics['queue_lengths']),
            'mean_phase_switches': np.mean(metrics['phase_switches'])
        }
        
        return stats, metrics
    
    def compare_controllers(self):
        """Compare all controllers"""
        print("\n" + "="*60)
        print("CONTROLLER COMPARISON")
        print("="*60)
        
        controllers = [
            (FixedTimeController(60), "Fixed-Time (60s)"),
            (AdaptiveFixedTimeController(), "Adaptive Fixed-Time"),
            (ActuatedController(), "Actuated (Webster)"),
            (MaxPressureController(), "Max-Pressure"),
        ]
        
        try:
            agent = self.load_dqn_agent()
            if agent is not None:
                controllers.append((agent, "DQN (Trained)"))
        except Exception as e:
            print(f"Could not load DQN agent: {e}")
        
        all_stats = {}
        all_metrics = {}
        
        for controller, name in controllers:
            stats, metrics = self.evaluate_controller(controller, name)
            all_stats[name] = stats
            all_metrics[name] = metrics
        
        self.print_comparison(all_stats)
        
        self.plot_comparison(all_stats, all_metrics)
        
        return all_stats, all_metrics
    
    def load_dqn_agent(self):
        """Load trained DQN agent"""
        model_path = 'models\\dqn_best.pth'
        
        if not os.path.exists(model_path):
            print(f"Model not found: {model_path}")
            return None
        
        config = {
            'learning_rate': 0.001,
            'gamma': 0.99,
            'epsilon_start': 0.01,  
            'epsilon_min': 0.01,
            'epsilon_decay': 1.0,
            'batch_size': 64,
            'buffer_size': 50000,
            'target_update_frequency': 100,
            'hidden_dims': [128, 128]
        }
        
        agent = DQNAgent(
            state_dim=self.env.observation_space.shape[0],
            action_dim=self.env.action_space.n,
            config=config
        )
        
        agent.load(model_path)
        agent.policy_net.eval()
        
        return agent
    
    def print_comparison(self, all_stats: Dict):
        """Print comparison table"""
        print("\n" + "="*80)
        print(f"{'Controller':<30} {'Reward':>10} {'Wait Time':>12} {'Vehicles':>10} {'Switches':>10}")
        print("="*80)
        
        for name, stats in all_stats.items():
            print(f"{name:<30} "
                f"{stats['mean_reward']:>10.2f} "
                f"{stats['mean_wait_time']:>12.2f}s "
                f"{stats['mean_vehicles_served']:>10.0f} "
                f"{stats['mean_phase_switches']:>10.0f}")
        
        print("="*80)
        
        best_reward = max(all_stats.items(), key=lambda x: x[1]['mean_reward'])
        best_wait = min(all_stats.items(), key=lambda x: x[1]['mean_wait_time'])
        best_throughput = max(all_stats.items(), key=lambda x: x[1]['mean_vehicles_served'])
        
        print(f"\nBest Reward: {best_reward[0]}")
        print(f"Best Wait Time: {best_wait[0]}")
        print(f"Best Throughput: {best_throughput[0]}")
        print("="*80 + "\n")
    
    def plot_comparison(self, all_stats: Dict, all_metrics: Dict):
        """Plot comparison charts"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        controllers = list(all_stats.keys())
        
        rewards = [all_stats[c]['mean_reward'] for c in controllers]
        reward_stds = [all_stats[c]['std_reward'] for c in controllers]
        
        axes[0, 0].bar(range(len(controllers)), rewards, yerr=reward_stds, capsize=5)
        axes[0, 0].set_xticks(range(len(controllers)))
        axes[0, 0].set_xticklabels(controllers, rotation=45, ha='right')
        axes[0, 0].set_ylabel('Average Reward')
        axes[0, 0].set_title('Reward Comparison')
        axes[0, 0].grid(True, alpha=0.3)
        
        wait_times = [all_stats[c]['mean_wait_time'] for c in controllers]
        wait_stds = [all_stats[c]['std_wait_time'] for c in controllers]
        
        axes[0, 1].bar(range(len(controllers)), wait_times, yerr=wait_stds, capsize=5)
        axes[0, 1].set_xticks(range(len(controllers)))
        axes[0, 1].set_xticklabels(controllers, rotation=45, ha='right')
        axes[0, 1].set_ylabel('Average Wait Time (s)')
        axes[0, 1].set_title('Wait Time Comparison')
        axes[0, 1].grid(True, alpha=0.3)
        
        throughputs = [all_stats[c]['mean_vehicles_served'] for c in controllers]
        
        axes[1, 0].bar(range(len(controllers)), throughputs)
        axes[1, 0].set_xticks(range(len(controllers)))
        axes[1, 0].set_xticklabels(controllers, rotation=45, ha='right')
        axes[1, 0].set_ylabel('Vehicles Served')
        axes[1, 0].set_title('Throughput Comparison')
        axes[1, 0].grid(True, alpha=0.3)
        
        reward_data = [all_metrics[c]['rewards'] for c in controllers]
        
        axes[1, 1].boxplot(reward_data, labels=controllers)
        axes[1, 1].set_xticklabels(controllers, rotation=45, ha='right')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_title('Reward Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        os.makedirs('results\\figures', exist_ok=True)
        plt.savefig('results\\figures\\controller_comparison.png', dpi=150, bbox_inches='tight')
        print("Comparison plot saved to results\\figures\\controller_comparison.png")
        plt.show()

def main():
    """Main evaluation"""
    evaluator = Evaluator(num_episodes=100)
    all_stats, all_metrics = evaluator.compare_controllers()

if __name__ == '__main__':
    main()