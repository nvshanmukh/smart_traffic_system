# Smart Traffic Light System

AI-powered traffic management using Computer Vision, Reinforcement Learning, and Federated Learning.

## 🚀 Quick Start (Windows)

### Prerequisites
- Python 3.8 or higher
- pip
- (Optional) NVIDIA GPU with CUDA support

### Installation

1. Clone the repository:
```cmd
git clone <your-repo-url>
cd smart-traffic-system
```

2. Create virtual environment:
```cmd
python -m venv traffic_env
traffic_env\Scripts\activate
```

3. Install dependencies:
```cmd
pip install -r requirements.txt
```

4. Download YOLO model:
```cmd
python scripts\download_models.py
```

5. Verify installation:
```cmd
python scripts\verify_installation.py
```

## 📁 Project Structure
```
smart-traffic-system/
├── src/                    # Source code
│   ├── computer_vision/    # CV module
│   ├── environment/        # Traffic simulation
│   ├── reinforcement_learning/  # RL agents
│   └── federated_learning/ # FL implementation
├── configs/                # Configuration files
├── models/                 # Saved models
├── results/                # Experimental results
└── tests/                  # Unit tests
```

## 🎯 Features

- Computer Vision vehicle detection using YOLOv8
- Reinforcement Learning traffic control (DQN)
- Federated Learning for multi-intersection coordination
- Real-time visualization
- Comprehensive evaluation metrics

## 📊 Usage

Coming soon...

## 📝 License

MIT License