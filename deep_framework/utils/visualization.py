import os
from typing import Dict, List, Optional
import numpy as np


try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed. Visualization will not work.")
    print("Install it with: pip install matplotlib")


def plot_loss_curves(train_losses: List[float],
                     val_losses: Optional[List[float]] = None,
                     epochs: Optional[int] = None,
                     title: str = "Training Loss",
                     xlabel: str = "Epoch",
                     ylabel: str = "Loss",
                     save_path: Optional[str] = None,
                     show: bool = True,
                     figsize: tuple = (10, 6)):
    if not MATPLOTLIB_AVAILABLE:
        print("Error: matplotlib not available for plotting.")
        return None
    
    if epochs is None:
        epochs = len(train_losses)
    
    plt.figure(figsize=figsize)
    
    x_values = list(range(1, epochs + 1))
    plt.plot(x_values, train_losses, 'b-', linewidth=2, label='Training Loss')
    
    if val_losses is not None and len(val_losses) > 0:
        val_epochs = min(len(val_losses), epochs)
        plt.plot(x_values[:val_epochs], val_losses[:val_epochs], 'r-', 
                 linewidth=2, label='Validation Loss')
    
    plt.title(title, fontsize=14)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Loss curve saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_accuracy_curves(train_accuracies: List[float],
                          val_accuracies: Optional[List[float]] = None,
                          epochs: Optional[int] = None,
                          title: str = "Training Accuracy",
                          xlabel: str = "Epoch",
                          ylabel: str = "Accuracy (%)",
                          save_path: Optional[str] = None,
                          show: bool = True,
                          figsize: tuple = (10, 6)):
    if not MATPLOTLIB_AVAILABLE:
        print("Error: matplotlib not available for plotting.")
        return None
    
    if epochs is None:
        epochs = len(train_accuracies)
    
    plt.figure(figsize=figsize)
    
    x_values = list(range(1, epochs + 1))
    plt.plot(x_values, train_accuracies, 'b-', linewidth=2, label='Training Accuracy')
    
    if val_accuracies is not None and len(val_accuracies) > 0:
        val_epochs = min(len(val_accuracies), epochs)
        plt.plot(x_values[:val_epochs], val_accuracies[:val_epochs], 'r-', 
                 linewidth=2, label='Validation Accuracy')
    
    plt.title(title, fontsize=14)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.ylim(0, 100)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Accuracy curve saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_training_history(history: Dict[str, List[float]],
                          save_dir: Optional[str] = None,
                          show: bool = True,
                          figsize: tuple = (12, 5)):
    if not MATPLOTLIB_AVAILABLE:
        print("Error: matplotlib not available for plotting.")
        return None
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    epochs = len(history.get('train_loss', []))
    x_values = list(range(1, epochs + 1))
    
    if 'train_loss' in history:
        ax1.plot(x_values, history['train_loss'], 'b-', linewidth=2, label='Train')
    if 'val_loss' in history and len(history['val_loss']) > 0:
        ax1.plot(x_values[:len(history['val_loss'])], history['val_loss'], 'r-', 
                 linewidth=2, label='Validation')
    ax1.set_title('Loss Curve', fontsize=14)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=12)
    
    if 'train_acc' in history:
        ax2.plot(x_values, history['train_acc'], 'b-', linewidth=2, label='Train')
    if 'val_acc' in history and len(history['val_acc']) > 0:
        ax2.plot(x_values[:len(history['val_acc'])], history['val_acc'], 'r-', 
                 linewidth=2, label='Validation')
    ax2.set_title('Accuracy Curve', fontsize=14)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=12)
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'training_history.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_samples(images: np.ndarray,
                      labels: Optional[np.ndarray] = None,
                      predictions: Optional[np.ndarray] = None,
                      num_samples: int = 10,
                      title: str = "Sample Images",
                      save_path: Optional[str] = None,
                      show: bool = True,
                      figsize: tuple = (15, 3)):
    if not MATPLOTLIB_AVAILABLE:
        print("Error: matplotlib not available for plotting.")
        return None
    
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(1, num_samples, figsize=figsize)
    if num_samples == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes[:num_samples]):
        img = images[i]
        
        if img.ndim == 1:
            img_size = int(np.sqrt(len(img)))
            img = img.reshape(img_size, img_size)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = img[:, :, 0]
        
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        
        subtitle_parts = []
        if labels is not None:
            label_val = labels[i]
            if label_val.ndim > 0:
                label_val = label_val.argmax() if len(label_val) > 1 else label_val[0]
            subtitle_parts.append(f"True: {int(label_val)}")
        
        if predictions is not None:
            pred_val = predictions[i]
            if pred_val.ndim > 0:
                pred_val = pred_val.argmax() if len(pred_val) > 1 else pred_val[0]
            subtitle_parts.append(f"Pred: {int(pred_val)}")
        
        if subtitle_parts:
            ax.set_title("\n".join(subtitle_parts), fontsize=10)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Sample visualization saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()
