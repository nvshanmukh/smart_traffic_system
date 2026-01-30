# src\evaluation\visualize_performance.py
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from src.environment.traffic_env import TrafficIntersectionEnv
from src.environment.visualization import TrafficVisualizer
from src.reinforcement_learning.dqn_agent import DQNAgent
from src.baselines.fixed_time_controller import FixedTimeController

class PerformanceVisualizer:
    """Visualize controller performance"""
    
    def __init__(self):
        self.env = TrafficIntersectionEnv()
        self.viz = TrafficVisualizer()
    
    def visualize_episode(self, controller, controller_name: str, 
                        save_path: str = None):
        """Visualize one episode with animation"""
        print(f"Visualizing {controller_name}...")
        
        state, _ = self.env.reset()
        if hasattr(controller, 'reset'):
            controller.reset()
        
        history = {
            'queues': [],
            'phases': [],
            'rewards': [],
            'wait_times': []
        }
        
        done = False
        step = 0
        
        plt.ion()
        fig = plt.figure(figsize=(12, 8))
        
        while not done and step < 500:
            if hasattr(controller, 'select_action'):
                action = controller.select_action(state, training=False)
            else:
                action = controller.get_action(state)
            
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            history['queues'].append(self.env.vehicle_queues.copy())
            history['phases'].append(self.env.current_phase)
            history['rewards'].append(reward)
            history['wait_times'].append(info['avg_wait_time'])
            
            if step % 10 == 0:
                plt.clf()
                
                gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
                ax1 = fig.add_subplot(gs[0, :])
                ax2 = fig.add_subplot(gs[1, 0])
                ax3 = fig.add_subplot(gs[1, 1])
                
                if len(history['queues']) > 1:
                    queues_array = np.array(history['queues'])
                    steps_array = np.arange(len(queues_array))
                    
                    ax1.plot(steps_array, queues_array[:, 0], label='North', alpha=0.7)
                    ax1.plot(steps_array, queues_array[:, 1], label='South', alpha=0.7)
                    ax1.plot(steps_array, queues_array[:, 2], label='East', alpha=0.7)
                    ax1.plot(steps_array, queues_array[:, 3], label='West', alpha=0.7)
                    ax1.set_xlabel('Step')
                    ax1.set_ylabel('Queue Length')
                    ax1.set_title(f'{controller_name} - Queue Evolution')
                    ax1.legend()
                    ax1.grid(True, alpha=0.3)
                
                ax2.bar(['North', 'South', 'East', 'West'], self.env.vehicle_queues)
                ax2.set_ylabel('Vehicles')
                ax2.set_title(f'Current Queues (Step {step})')
                ax2.set_ylim([0, 30])
                
                if self.env.current_phase == 0:
                    ax2.patches[0].set_color('green')
                    ax2.patches[1].set_color('green')
                else:
                    ax2.patches[2].set_color('green')
                    ax2.patches[3].set_color('green')
                
                if len(history['wait_times']) > 1:
                    ax3.plot(history['wait_times'], label='Avg Wait Time')
                    ax3.set_xlabel('Step')
                    ax3.set_ylabel('Wait Time (s)')
                    ax3.set_title('Average Wait Time')
                    ax3.legend()
                    ax3.grid(True, alpha=0.3)
                
                plt.pause(0.01)
            
            state = next_state
            step += 1
        
        plt.ioff()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        plt.show()
        
        return history
    
    def compare_episode_side_by_side(self):
        """Compare two controllers side by side"""
        print("Comparing Fixed-Time vs DQN...")
        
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
        
        dqn_agent = DQNAgent(
            state_dim=self.env.observation_space.shape[0],
            action_dim=self.env.action_space.n,
            config=config
        )
        
        if os.path.exists('models\\dqn_best.pth'):
            dqn_agent.load('models\\dqn_best.pth')
        else:
            print("DQN model not found. Using random policy.")
        
        fixed_time = FixedTimeController(60)
        
        controllers = [
            (fixed_time, "Fixed-Time"),
            (dqn_agent, "DQN")
        ]
        
        histories = []
        
        for controller, name in controllers:
            state, _ = self.env.reset(seed=42) 
            if hasattr(controller, 'reset'):
                controller.reset()
            
            history = {'queues': [], 'phases': [], 'rewards': []}
            
            done = False
            step = 0
            
            while not done and step < 500:
                if hasattr(controller, 'select_action'):
                    action = controller.select_action(state, training=False)
                else:
                    action = controller.get_action(state)
                
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                history['queues'].append(self.env.vehicle_queues.copy())
                history['phases'].append(self.env.current_phase)
                history['rewards'].append(reward)
                
                state = next_state
                step += 1
            
            histories.append((name, history))
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        colors = ['blue', 'red']
        
        for idx, (name, history) in enumerate(histories):
            queues_array = np.array(history['queues'])
            steps = np.arange(len(queues_array))
            
            total_queue = queues_array.sum(axis=1)
            axes[0, 0].plot(steps, total_queue, label=name, 
                        color=colors[idx], alpha=0.7)
            
            cumulative_reward = np.cumsum(history['rewards'])
            axes[0, 1].plot(steps, cumulative_reward, label=name, 
                        color=colors[idx], alpha=0.7)
            
            phases = np.array(history['phases'])
            switches = np.diff(phases) != 0
            switch_times = np.where(switches)[0]
            axes[1, 0].eventplot([switch_times], colors=colors[idx], 
                                label=name, lineoffsets=idx+1, linelengths=0.5)
            
            avg_queues = queues_array.mean(axis=0)
            axes[1, 1].bar(np.arange(4) + idx*0.35, avg_queues, 
                        width=0.35, label=name, alpha=0.7)
        
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Total Queue Length')
        axes[0, 0].set_title('Total Queue Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Cumulative Reward')
        axes[0, 1].set_title('Cumulative Reward Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_yticks([1, 2])
        axes[1, 0].set_yticklabels([histories[0][0], histories[1][0]])
        axes[1, 0].set_title('Phase Switch Events')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_xticks(np.arange(4) + 0.175)
        axes[1, 1].set_xticklabels(['North', 'South', 'East', 'West'])
        axes[1, 1].set_ylabel('Average Queue Length')
        axes[1, 1].set_title('Average Queue per Lane')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        os.makedirs('results\\figures', exist_ok=True)
        plt.savefig('results\\figures\\side_by_side_comparison.png', 
                dpi=150, bbox_inches='tight')
        print("Side-by-side comparison saved to results\\figures\\side_by_side_comparison.png")
        plt.show()

def main():
    """Main visualization"""
    visualizer = PerformanceVisualizer()
    
    fixed_time = FixedTimeController(60)
    visualizer.visualize_episode(fixed_time, "Fixed-Time Controller",
                                'results\\figures\\fixed_time_episode.png')
    
    visualizer.compare_episode_side_by_side()

if __name__ == '__main__':
    main()