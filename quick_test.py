import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
np.random.seed(42)

print("=" * 60)
print("Quick Test: Deep Learning Framework on MNIST (Subset)")
print("=" * 60)

from deep_framework.core.tensor import Tensor
from deep_framework.core.module import Module, Sequential
from deep_framework.core.optim import SGD
from deep_framework.core.loss import CrossEntropyLoss
from deep_framework.layers.linear import Linear
from deep_framework.layers.activation import ReLU
from deep_framework.layers.dropout import Dropout
from deep_framework.data.dataloader import DataLoader, TensorDataset

print("\n1. Creating synthetic MNIST-like data...")
num_samples = 1000
input_size = 784
num_classes = 10

X_train = np.random.randn(num_samples, input_size).astype(np.float64)
y_train = np.random.randint(0, num_classes, num_samples).astype(np.float64)

X_test = np.random.randn(200, input_size).astype(np.float64)
y_test = np.random.randint(0, num_classes, 200).astype(np.float64)

print(f"   Training samples: {num_samples}")
print(f"   Test samples: 200")
print(f"   Input size: {input_size}")

print("\n2. Building model...")
model = Sequential(
    Linear(784, 256),
    ReLU(),
    Dropout(0.2),
    Linear(256, 128),
    ReLU(),
    Dropout(0.2),
    Linear(128, 10)
)
print(f"   Model: {model}")

print("\n3. Setting up training...")
batch_size = 32
learning_rate = 0.1
num_epochs = 10
weight_decay = 0.0005

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = TensorDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

criterion = CrossEntropyLoss(reduction='mean')
optimizer = SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
model.set_l2_regularization(weight_decay)

print(f"   Batch size: {batch_size}")
print(f"   Learning rate: {learning_rate}")
print(f"   Epochs: {num_epochs}")
print(f"   Weight decay (L2): {weight_decay}")

print("\n4. Training...")

def calculate_accuracy(outputs, labels):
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

train_losses = []
train_accuracies = []

for epoch in range(1, num_epochs + 1):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0
    
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        l2_loss = model.l2_regularization_loss()
        if l2_loss > 0:
            loss = loss + Tensor(l2_loss, requires_grad=True)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.data
        acc = calculate_accuracy(outputs, batch_y)
        total_acc += acc
        num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_acc = total_acc / num_batches
    train_losses.append(avg_loss)
    train_accuracies.append(avg_acc)
    
    print(f"   Epoch [{epoch}/{num_epochs}] - Loss: {avg_loss:.4f}, Acc: {avg_acc:.2f}%")

print("\n5. Evaluating on test set...")
model.eval()
test_loss = 0.0
test_acc = 0.0
num_batches = 0

for batch_X, batch_y in test_loader:
    outputs = model(batch_X)
    loss = criterion(outputs, batch_y)
    test_loss += loss.data
    acc = calculate_accuracy(outputs, batch_y)
    test_acc += acc
    num_batches += 1

avg_test_loss = test_loss / num_batches
avg_test_acc = test_acc / num_batches
print(f"   Test Loss: {avg_test_loss:.4f}")
print(f"   Test Accuracy: {avg_test_acc:.2f}%")

print("\n6. Testing model save/load...")
from deep_framework.utils.checkpoint import save_checkpoint, load_checkpoint

checkpoint_path = "./test_checkpoint.pkl"
save_checkpoint(model, optimizer, epoch=num_epochs, loss=avg_loss, filepath=checkpoint_path)

new_model = Sequential(
    Linear(784, 256),
    ReLU(),
    Dropout(0.2),
    Linear(256, 128),
    ReLU(),
    Dropout(0.2),
    Linear(128, 10)
)
new_optimizer = SGD(new_model.parameters(), lr=learning_rate, momentum=0.9)

load_info = load_checkpoint(new_model, checkpoint_path, new_optimizer)
print(f"   Loaded checkpoint from epoch {load_info['epoch']}")

os.remove(checkpoint_path)
print("   Checkpoint file cleaned up")

print("\n" + "=" * 60)
print("QUICK TEST COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nSummary:")
print(f"   - Final training loss: {train_losses[-1]:.4f}")
print(f"   - Final training accuracy: {train_accuracies[-1]:.2f}%")
print(f"   - Test accuracy: {avg_test_acc:.2f}%")
print(f"   - Loss decreased: {train_losses[-1] < train_losses[0]}")
print(f"   - Model save/load: OK")
