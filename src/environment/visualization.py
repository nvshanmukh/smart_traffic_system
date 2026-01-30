import matplotlib.pyplot as plt
import numpy as np

class TrafficVisualizer:
    """
    Helper class for visualizing traffic environment state
    """

    def __init__(self, num_lanes=4):
        self.num_lanes = num_lanes
        self.lane_names = ['North', 'South', 'East', 'West']

    def plot_queues(self, queues, title="Queue Lengths"):
        """
        queues: array-like of shape (4,)
        """
        plt.figure(figsize=(6, 4))
        plt.bar(self.lane_names, queues)
        plt.ylabel("Vehicles")
        plt.title(title)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()

    def plot_queue_history(self, queue_history):
        """
        queue_history: list of [N, S, E, W]
        """
        queue_history = np.array(queue_history)

        plt.figure(figsize=(10, 5))
        for i, lane in enumerate(self.lane_names):
            plt.plot(queue_history[:, i], label=lane)

        plt.xlabel("Step")
        plt.ylabel("Queue Length")
        plt.title("Queue Evolution Over Time")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()