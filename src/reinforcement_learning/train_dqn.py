import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import numpy as np
import yaml
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.environment.traffic_env import TrafficIntersectionEnv
from src.reinforcement_learning.dqn_agent import DQNAgent

class DQNTrainer:
    """Trainer for DQN agent"""
    
    def __init__(self, config_path: str = 'configs\\rl_config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.env = TrafficIntersectionEnv(self.config['environment'])
        
        agent_config = self.config['agent']
        agent_config.update(self.config['reward'])  
        
        self.agent = DQNAgent(
            state_dim=self.env.observation_space.shape[0],
            action_dim=self.env.action_space.n,
            config=agent_config
        )
        
        self.num_episodes = self.config['training']['num_episodes']
        self.max_steps = self.config['training']['max_steps_per_episode']
        self.save_frequency = self.config['training']['save_frequency']
        
        self.setup_logging()
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_wait_times = []
        self.episode_vehicles_served = []
    
    def setup_logging(self):
        """Setup tensorboard logging"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = f'results\\logs\\dqn_{timestamp}'
        self.writer = SummaryWriter(log_dir)
        print(f"Logging to: {log_dir}")
        
        self.model_dir = 'models'
        os.makedirs(self.model_dir, exist_ok=True)
    
    def train_episode(self, episode: int) -> dict:
        """Train for one episode"""
        state, _ = self.env.reset()
        episode_reward = 0
        episode_loss = 0
        loss_count = 0
        done = False
        step = 0
        
        while not done and step < self.max_steps:
            action = self.agent.select_action(state, training=True)
            
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            self.agent.store_transition(state, action, reward, next_state, done)
            
            loss = self.agent.train()
            if loss > 0:
                episode_loss += loss
                loss_count += 1
            
            state = next_state
            episode_reward += reward
            step += 1
        
        avg_loss = episode_loss / loss_count if loss_count > 0 else 0
        
        stats = {
            'reward': episode_reward,
            'length': step,
            'avg_loss': avg_loss,
            'avg_wait_time': info['avg_wait_time'],
            'vehicles_served': info['vehicles_served'],
            'total_vehicles': info['total_vehicles'],
            'phase_switches': info['phase_switches']
        }
        
        return stats
    
    def train(self):
        """Main training loop"""
        print("\n" + "="*60)
        print("Starting DQN Training")
        print("="*60)
        print(f"Episodes: {self.num_episodes}")
        print(f"Max steps per episode: {self.max_steps}")
        print(f"Device: {self.agent.device}")
        print("="*60 + "\n")
        
        best_reward = float('-inf')
        
        for episode in tqdm(range(self.num_episodes), desc="Training"):
            stats = self.train_episode(episode)
            
            self.episode_rewards.append(stats['reward'])
            self.episode_lengths.append(stats['length'])
            self.episode_wait_times.append(stats['avg_wait_time'])
            self.episode_vehicles_served.append(stats['vehicles_served'])
            
            self.writer.add_scalar('Training/Reward', stats['reward'], episode)
            self.writer.add_scalar('Training/Loss', stats['avg_loss'], episode)
            self.writer.add_scalar('Training/Epsilon', self.agent.epsilon, episode)
            self.writer.add_scalar('Training/AvgWaitTime', stats['avg_wait_time'], episode)
            self.writer.add_scalar('Training/VehiclesServed', stats['vehicles_served'], episode)
            self.writer.add_scalar('Training/Phase_Switches', stats['phase_switches'], episode)
            
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_wait = np.mean(self.episode_wait_times[-10:])
                
                tqdm.write(f"\nEpisode {episode + 1}/{self.num_episodes}")
                tqdm.write(f"  Avg Reward (last 10): {avg_reward:.2f}")
                tqdm.write(f"  Avg Wait Time: {avg_wait:.2f}s")
                tqdm.write(f"  Epsilon: {self.agent.epsilon:.4f}")
                tqdm.write(f"  Buffer Size: {len(self.agent.memory)}")
            
            if stats['reward'] > best_reward:
                best_reward = stats['reward']
                self.agent.save(os.path.join(self.model_dir, 'dqn_best.pth'))
            
            if (episode + 1) % self.save_frequency == 0:
                self.agent.save(os.path.join(self.model_dir, f'dqn_episode_{episode+1}.pth'))
        
        self.agent.save(os.path.join(self.model_dir, 'dqn_final.pth'))
        
        print("\n" + "="*60)
        print("Training Completed!")
        print("="*60)
        print(f"Best Reward: {best_reward:.2f}")
        print(f"Final Epsilon: {self.agent.epsilon:.4f}")
        print(f"Models saved to: {self.model_dir}")
        print("="*60 + "\n")
        
        self.writer.close()
    
    def plot_training_curves(self):
        """Plot training curves"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        axes[0, 0].plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        axes[0, 0].plot(self._smooth(self.episode_rewards, 50), label='Smoothed (50)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Training Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(self.episode_wait_times, alpha=0.3, label='Avg Wait Time')
        axes[0, 1].plot(self._smooth(self.episode_wait_times, 50), label='Smoothed (50)')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Average Wait Time (s)')
        axes[0, 1].set_title('Average Waiting Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(self.episode_lengths, alpha=0.3, label='Episode Length')
        axes[1, 0].plot(self._smooth(self.episode_lengths, 50), label='Smoothed (50)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].set_title('Episode Length')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(self.episode_vehicles_served, alpha=0.3, label='Vehicles Served')
        axes[1, 1].plot(self._smooth(self.episode_vehicles_served, 50), label='Smoothed (50)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Vehicles')
        axes[1, 1].set_title('Vehicles Served per Episode')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        os.makedirs('results\\figures', exist_ok=True)
        plt.savefig('results\\figures\\dqn_training_curves.png', dpi=150, bbox_inches='tight')
        print("Training curves saved to results\\figures\\dqn_training_curves.png")
        plt.show()
    
    def _smooth(self, data, window=50):
        """Smooth data using moving average"""
        if len(data) < window:
            return data
        
        smoothed = []
        for i in range(len(data)):
            start = max(0, i - window // 2)
            end = min(len(data), i + window // 2)
            smoothed.append(np.mean(data[start:end]))
        
        return smoothed

def main():
    """Main training function"""
    trainer = DQNTrainer()
    
    trainer.train()
    
    trainer.plot_training_curves()

if __name__ == '__main__':
    main()