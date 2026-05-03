import os
import pickle
from typing import Dict, Any, Optional
from ..core.module import Module
from ..core.optim import Optimizer


def save_checkpoint(model: Module, 
                    optimizer: Optional[Optimizer] = None,
                    epoch: int = 0,
                    loss: float = 0.0,
                    filepath: str = "./checkpoints/checkpoint.pkl"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'epoch': epoch,
        'loss': loss,
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    with open(filepath, 'wb') as f:
        pickle.dump(checkpoint, f)
    
    print(f"Checkpoint saved to {filepath}")
    return filepath


def load_checkpoint(model: Module,
                    filepath: str,
                    optimizer: Optional[Optimizer] = None,
                    strict: bool = True) -> Dict[str, Any]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        checkpoint = pickle.load(f)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {filepath}")
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'loss': checkpoint.get('loss', 0.0),
    }


def save_model(model: Module, filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model saved to {filepath}")
    return filepath


def load_model(filepath: str) -> Module:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found:: {filepath}")
    
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    print(f"Model loaded from {filepath}")
    return model
