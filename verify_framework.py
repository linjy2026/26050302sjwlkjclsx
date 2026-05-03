import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
np.random.seed(42)

print("=" * 70)
print("Deep Learning Framework Verification")
print("=" * 70)

from deep_framework.core.tensor import Tensor
from deep_framework.core.module import Module, Sequential
from deep_framework.core.optim import SGD
from deep_framework.core.loss import CrossEntropyLoss, MSELoss
from deep_framework.layers.linear import Linear
from deep_framework.layers.activation import ReLU, Sigmoid
from deep_framework.layers.dropout import Dropout

print("\n" + "=" * 70)
print("Test 1: Linear Regression (learn y = 2x + 3)")
print("=" * 70)

X_data = np.random.rand(100, 1) * 10
y_data = 2 * X_data + 3 + np.random.randn(100, 1) * 0.1

X = Tensor(X_data, requires_grad=False)
y = Tensor(y_data, requires_grad=False)

model = Linear(1, 1)
criterion = MSELoss()
optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)

print(f"\nInitial: weight={model.weight.data[0,0]:.4f}, bias={model.bias.data[0,0]:.4f}")
print(f"Expected: weight=2.0, bias=3.0")

for epoch in range(1000):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}: Loss={loss.data:.6f}, weight={model.weight.data[0,0]:.4f}, bias={model.bias.data[0,0]:.4f}")

w_learned = model.weight.data[0, 0]
b_learned = model.bias.data[0, 0]

print(f"\nFinal: weight={w_learned:.4f}, bias={b_learned:.4f}")

assert abs(w_learned - 2.0) < 0.2, f"Weight {w_learned} not close to 2.0"
assert abs(b_learned - 3.0) < 0.3, f"Bias {b_learned} not close to 3.0"
print("[OK] Linear Regression Test PASSED!")

print("\n" + "=" * 70)
print("Test 2: XOR Problem (Non-linear classification)")
print("=" * 70)

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
y_xor = np.array([0, 1, 1, 0], dtype=np.float64)

X = Tensor(X_xor, requires_grad=False)
y = Tensor(y_xor, requires_grad=False)

model = Sequential(
    Linear(2, 4),
    Sigmoid(),
    Linear(4, 2)
)

criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=0.5, momentum=0.9)

print("\nTraining...")
for epoch in range(2000):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 500 == 0:
        predictions = np.argmax(outputs.data, axis=1)
        accuracy = np.mean(predictions == y_xor) * 100
        print(f"Epoch {epoch+1}: Loss={loss.data:.4f}, Acc={accuracy:.1f}%")

model.eval()
outputs = model(X)
predictions = np.argmax(outputs.data, axis=1)
print(f"\nFinal predictions: {predictions}")
print(f"Expected:          {y_xor.astype(int)}")

accuracy = np.mean(predictions == y_xor) * 100
print(f"Accuracy: {accuracy:.1f}%")
assert accuracy == 100.0, "XOR test failed!"
print("[OK] XOR Test PASSED!")

print("\n" + "=" * 70)
print("Test 3: Dropout Layer")
print("=" * 70)

dropout = Dropout(p=0.5)
x = Tensor(np.ones((100, 100)))

dropout.train()
out_train = dropout(x)
zero_count_train = np.sum(out_train.data == 0)
print(f"\nTrain mode: {zero_count_train} zeros out of 10000 (expected ~5000)")
assert zero_count_train > 0, "Dropout should zero elements in train mode"

dropout.eval()
out_eval = dropout(x)
zero_count_eval = np.sum(out_eval.data == 0)
print(f"Eval mode: {zero_count_eval} zeros out of 10000 (expected 0)")
assert zero_count_eval == 0, "Dropout should not zero elements in eval mode"

print("[OK] Dropout Test PASSED!")

print("\n" + "=" * 70)
print("Test 4: L2 Regularization")
print("=" * 70)

model = Sequential(
    Linear(10, 5),
    ReLU(),
    Linear(5, 2)
)

model.set_l2_regularization(0.001)
reg_loss = model.l2_regularization_loss()

print(f"\nL2 regularization loss: {reg_loss:.6f}")
assert reg_loss > 0, "L2 regularization loss should be positive"
print("[OK] L2 Regularization Test PASSED!")

print("\n" + "=" * 70)
print("Test 5: Model Save/Load")
print("=" * 70)

from deep_framework.utils.checkpoint import save_checkpoint, load_checkpoint

model1 = Sequential(
    Linear(10, 5),
    ReLU(),
    Linear(5, 2)
)

optimizer1 = SGD(model1.parameters(), lr=0.01, momentum=0.9)

X_test = Tensor(np.random.randn(3, 10))
output_before = model1(X_test)

checkpoint_path = "./temp_checkpoint.pkl"
save_checkpoint(model1, optimizer1, epoch=10, loss=0.5, filepath=checkpoint_path)

model2 = Sequential(
    Linear(10, 5),
    ReLU(),
    Linear(5, 2)
)
optimizer2 = SGD(model2.parameters(), lr=0.01, momentum=0.9)

load_info = load_checkpoint(model2, checkpoint_path, optimizer2)

output_after = model2(X_test)

assert np.allclose(output_before.data, output_after.data), "Model outputs differ after load!"
print(f"\nLoaded from epoch {load_info['epoch']}")
print("[OK] Model Save/Load Test PASSED!")

os.remove(checkpoint_path)

print("\n" + "=" * 70)
print("Test 6: DataLoader")
print("=" * 70)

from deep_framework.data.dataloader import DataLoader, TensorDataset

X_data = np.random.randn(100, 10)
y_data = np.random.randint(0, 3, 100)

dataset = TensorDataset(X_data, y_data)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

print(f"\nDataset length: {len(dataset)}")
print(f"Number of batches: {len(dataloader)}")

batch_count = 0
for batch_X, batch_y in dataloader:
    batch_count += 1
    assert batch_X.shape[0] == batch_y.shape[0], "Batch sizes don't match!"
    assert batch_X.shape[1] == 10, "Input dimension wrong!"

print(f"Batches iterated: {batch_count}")
print("[OK] DataLoader Test PASSED!")

print("\n" + "=" * 70)
print("ALL TESTS PASSED!")
print("=" * 70)

print("""
Framework Features Verified:
[OK] Tensor with automatic differentiation (autograd)
[OK] Basic math operations (+, -, *, /, @, pow)
[OK] Neural network layers: Linear, ReLU, Sigmoid, Dropout
[OK] Loss functions: MSE, CrossEntropy
[OK] Optimizer: SGD (with momentum)
[OK] L2 regularization
[OK] Model save/load (checkpoints)
[OK] DataLoader for batch processing
[OK] Train/Eval mode switching
""")
