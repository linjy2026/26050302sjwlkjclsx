import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from typing import Dict, List, Optional

from deep_framework.core.tensor import Tensor
from deep_framework.core.module import Module, Sequential
from deep_framework.core.optim import SGD
from deep_framework.core.loss import CrossEntropyLoss
from deep_framework.layers.linear import Linear
from deep_framework.layers.activation import ReLU, Sigmoid
from deep_framework.layers.dropout import Dropout
from deep_framework.data.dataloader import DataLoader, TensorDataset
from deep_framework.data.mnist import load_mnist, to_one_hot
from deep_framework.utils.checkpoint import save_checkpoint, load_checkpoint
from deep_framework.utils.visualization import plot_training_history, visualize_samples


class MNISTClassifier(Module):
    def __init__(self, 
                 input_size: int = 784,
                 hidden_sizes: List[int] = [256, 128],
                 output_size: int = 10,
                 dropout_p: float = 0.2,
                 activation: str = 'relu'):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(Linear(prev_size, hidden_size))
            
            if activation.lower() == 'relu':
                layers.append(ReLU())
            elif activation.lower() == 'sigmoid':
                layers.append(Sigmoid())
            
            if dropout_p > 0:
                layers.append(Dropout(dropout_p))
            
            prev_size = hidden_size
        
        layers.append(Linear(prev_size, output_size))
        
        self.network = Sequential(*layers)
    
    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


def calculate_accuracy(outputs: Tensor, labels: Tensor) -> float:
    outputs_data = outputs.data
    labels_data = labels.data
    
    predictions = np.argmax(outputs_data, axis=1)
    
    if labels_data.ndim == 2 and labels_data.shape[1] > 1:
        true_labels = np.argmax(labels_data, axis=1)
    else:
        true_labels = labels_data.astype(np.int64)
        if true_labels.ndim > 1:
            true_labels = true_labels.flatten()
    
    correct = np.sum(predictions == true_labels)
    total = len(true_labels)
    
    return (correct / total) * 100


def train_epoch(model: Module,
                dataloader: DataLoader,
                criterion: Module,
                optimizer: SGD,
                device: str = 'cpu') -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = 0
    
    for batch_X, batch_y in dataloader:
        optimizer.zero_grad()
        
        outputs = model(batch_X)
        
        loss = criterion(outputs, batch_y)
        
        l2_loss = model.l2_regularization_loss()
        if l2_loss > 0:
            total_l2 = Tensor(l2_loss, requires_grad=True)
            loss = loss + total_l2
        
        loss.backward()
        
        optimizer.step()
        
        batch_loss = loss.data
        total_loss += batch_loss
        
        batch_acc = calculate_accuracy(outputs, batch_y)
        total_correct += batch_acc * len(batch_X.data) / 100
        total_samples += len(batch_X.data)
        num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'accuracy': (total_correct / total_samples) * 100 if total_samples > 0 else 0.0
    }


def validate(model: Module,
             dataloader: DataLoader,
             criterion: Module) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = 0
    
    for batch_X, batch_y in dataloader:
        outputs = model(batch_X)
        
        loss = criterion(outputs, batch_y)
        
        total_loss += loss.data
        
        batch_acc = calculate_accuracy(outputs, batch_y)
        total_correct += batch_acc * len(batch_X.data) / 100
        total_samples += len(batch_X.data)
        num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'accuracy': (total_correct / total_samples) * 100 if total_samples > 0 else 0.0
    }


def train(model: Module,
          train_loader: DataLoader,
          val_loader: Optional[DataLoader] = None,
          num_epochs: int = 10,
          lr: float = 0.01,
          momentum: float = 0.9,
          weight_decay: float = 0.0,
          nesterov: bool = False,
          checkpoint_dir: str = "./checkpoints",
          save_best: bool = True,
          plot_history: bool = True) -> Dict[str, List[float]]:
    criterion = CrossEntropyLoss(reduction='mean')
    
    optimizer = SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=nesterov
    )
    
    if weight_decay > 0:
        model.set_l2_regularization(weight_decay)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    
    print("=" * 60)
    print("Starting training...")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {lr}")
    print(f"Momentum: {momentum}")
    print(f"Weight decay (L2): {weight_decay}")
    print("=" * 60)
    
    for epoch in range(1, num_epochs + 1):
        train_stats = train_epoch(model, train_loader, criterion, optimizer)
        train_loss = train_stats['loss']
        train_acc = train_stats['accuracy']
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        val_loss = float('inf')
        val_acc = 0.0
        
        if val_loader is not None:
            val_stats = validate(model, val_loader, criterion)
            val_loss = val_stats['loss']
            val_acc = val_stats['accuracy']
            
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            if save_best and val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_path = os.path.join(checkpoint_dir, 'best_model.pkl')
                save_checkpoint(model, optimizer, epoch, val_loss, best_model_path)
        
        if epoch % 1 == 0:
            if val_loader is not None:
                print(f"Epoch [{epoch}/{num_epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            else:
                print(f"Epoch [{epoch}/{num_epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        if epoch % 5 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pkl')
            save_checkpoint(model, optimizer, epoch, train_loss, checkpoint_path)
    
    print("=" * 60)
    print("Training completed!")
    
    if plot_history:
        plot_training_history(history, save_dir=checkpoint_dir, show=False)
    
    return history


def test(model: Module, test_loader: DataLoader) -> Dict[str, float]:
    criterion = CrossEntropyLoss(reduction='mean')
    test_stats = validate(model, test_loader, criterion)
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print(f"Test Loss: {test_stats['loss']:.4f}")
    print(f"Test Accuracy: {test_stats['accuracy']:.2f}%")
    print("=" * 60)
    
    return test_stats


def main():
    np.random.seed(42)
    
    print("Loading MNIST dataset...")
    train_images, train_labels, test_images, test_labels = load_mnist(
        data_dir="./data",
        normalize=True,
        flatten=True,
        download_if_missing=True
    )
    
    print(f"Training samples: {len(train_images)}")
    print(f"Test samples: {len(test_images)}")
    print(f"Image shape: {train_images[0].shape}")
    
    num_val = int(0.1 * len(train_images))
    indices = np.arange(len(train_images))
    np.random.shuffle(indices)
    
    val_indices = indices[:num_val]
    train_indices = indices[num_val:]
    
    X_train = train_images[train_indices]
    y_train = train_labels[train_indices]
    X_val = train_images[val_indices]
    y_val = train_labels[val_indices]
    
    batch_size = 64
    
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    test_dataset = TensorDataset(test_images, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print("\nBuilding model...")
    model = MNISTClassifier(
        input_size=784,
        hidden_sizes=[256, 128],
        output_size=10,
        dropout_p=0.2,
        activation='relu'
    )
    
    print(f"Model architecture:\n{model}")
    
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=20,
        lr=0.1,
        momentum=0.9,
        weight_decay=0.0005,
        nesterov=False,
        checkpoint_dir="./checkpoints",
        save_best=True,
        plot_history=True
    )
    
    print("\nEvaluating on test set...")
    test_stats = test(model, test_loader)
    
    print("\nGenerating sample predictions...")
    try:
        import matplotlib.pyplot as plt
        
        sample_indices = np.random.choice(len(test_images), 10, replace=False)
        sample_images = test_images[sample_indices]
        sample_labels = test_labels[sample_indices]
        
        sample_X = Tensor(sample_images)
        model.eval()
        outputs = model(sample_X)
        predictions = np.argmax(outputs.data, axis=1)
        
        visualize_samples(
            images=sample_images,
            labels=sample_labels,
            predictions=predictions,
            num_samples=10,
            title="MNIST Sample Predictions",
            save_path="./checkpoints/sample_predictions.png",
            show=False
        )
        print("Sample predictions saved to ./checkpoints/sample_predictions.png")
    except ImportError:
        print("Matplotlib not installed, skipping visualization.")
    
    print("\n" + "=" * 60)
    print("All tasks completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
