import sys

def check_imports():
    """Verify all required packages are installed"""
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'cv2': 'OpenCV',
        'ultralytics': 'Ultralytics YOLO',
        'gymnasium': 'Gymnasium',
        'stable_baselines3': 'Stable Baselines3',
        'flwr': 'Flower',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'matplotlib': 'Matplotlib',
        'yaml': 'PyYAML',
    }
    
    print("Checking installed packages...\n")
    print("=" * 60)
    
    all_good = True
    for package, name in packages.items():
        try:
            if package == 'yaml':
                import yaml
            else:
                __import__(package)
            print(f"✓ {name:30s} - OK")
        except ImportError:
            print(f"✗ {name:30s} - NOT FOUND")
            all_good = False
    
    print("=" * 60)
    
    if all_good:
        print("\n✓ All packages installed successfully!")
        
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("ℹ CUDA not available (CPU only)")
    else:
        print("\n✗ Some packages are missing. Please install them.")
        return False
    
    return True

if __name__ == '__main__':
    success = check_imports()
    sys.exit(0 if success else 1)