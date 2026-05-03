import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from deep_framework.core.tensor import Tensor
from deep_framework.core.module import Module, Sequential
from deep_framework.core.optim import SGD
from deep_framework.core.loss import CrossEntropyLoss, MSELoss
from deep_framework.layers.linear import Linear
from deep_framework.layers.activation import ReLU, Sigmoid
from deep_framework.layers.dropout import Dropout
from deep_framework.data.dataloader import DataLoader, TensorDataset


def test_tensor_basic():
    print("Testing Tensor basic operations...")
    
    a = Tensor([1, 2, 3], requires_grad=True)
    b = Tensor([4, 5, 6], requires_grad=True)
    
    c = a + b
    assert np.allclose(c.data, [5, 7, 9]), "Addition failed"
    print("  Addition: OK")
    
    d = a * b
    assert np.allclose(d.data, [4, 10, 18]), "Multiplication failed"
    print("  Multiplication: OK")
    
    e = a - b
    assert np.allclose(e.data, [-3, -3, -3]), "Subtraction failed"
    print("  Subtraction: OK")
    
    f = b / a
    assert np.allclose(f.data, [4, 2.5, 2]), "Division failed"
    print("  Division: OK")
    
    print("Tensor basic operations: PASSED\n")


def test_tensor_autograd():
    print("Testing Tensor autograd...")
    
    x = Tensor([2.0], requires_grad=True)
    y = x * x + 2 * x + 1
    
    y.backward()
    
    expected_grad = 2 * 2 + 2
    assert np.allclose(x.grad, [expected_grad]), f"Autograd failed: expected {expected_grad}, got {x.grad}"
    print(f"  d(x^2 + 2x + 1)/dx at x=2: {x.grad} (expected: {expected_grad})")
    
    x2 = Tensor([3.0], requires_grad=True)
    y2 = x2.pow(2)
    y2.backward()
    assert np.allclose(x2.grad, [6.0]), f"Pow autograd failed: expected 6, got {x2.grad}"
    print("  pow() autograd: OK")
    
    print("Tensor autograd: PASSED\n")


def test_tensor_matmul():
    print("Testing Tensor matrix multiplication...")
    
    A = Tensor([[1, 2], [3, 4]], requires_grad=True)
    B = Tensor([[5, 6], [7, 8]], requires_grad=True)
    
    C = A @ B
    expected = np.array([[19, 22], [43, 50]])
    assert np.allclose(C.data, expected), f"Matmul failed:\n{C.data}\nExpected:\n{expected}"
    print("  Matrix multiplication result: OK")
    
    print("Tensor matrix multiplication: PASSED\n")


def test_linear_layer():
    print("Testing Linear layer...")
    
    linear = Linear(10, 5)
    x = Tensor(np.random.randn(3, 10), requires_grad=True)
    
    output = linear(x)
    assert output.shape == (3, 5), f"Linear output shape {output.shape} != (3, 5)"
    print(f"  Output shape: {output.shape} - OK")
    
    params = linear.parameters()
    assert len(params) == 2, f"Expected 2 parameters (weight, bias), got {len(params)}"
    print(f"  Number of parameters: {len(params)} - OK")
    
    print("Linear layer: PASSED\n")


def test_activations():
    print("Testing activation layers...")
    
    x = Tensor([-2, -1, 0, 1, 2], requires_grad=True)
    
    relu = ReLU()
    out_relu = relu(x)
    assert np.allclose(out_relu.data, [0, 0, 0, 1, 2]), f"ReLU failed: {out_relu.data}"
    print("  ReLU: OK")
    
    sigmoid = Sigmoid()
    out_sigmoid = sigmoid(x)
    expected_sigmoid = 1 / (1 + np.exp(-np.array([-2, -1, 0, 1, 2])))
    assert np.allclose(out_sigmoid.data, expected_sigmoid), f"Sigmoid failed"
    print("  Sigmoid: OK")
    
    print("Activation layers: PASSED\n")


def test_dropout():
    print("Testing Dropout layer...")
    
    dropout = Dropout(p=0.5)
    x = Tensor(np.ones((100, 100)), requires_grad=True)
    
    dropout.train()
    out_train = dropout(x)
    
    zero_count = np.sum(out_train.data == 0)
    assert zero_count > 0, "Dropout in train mode should zero some elements"
    print(f"  Train mode: {zero_count} elements zeroed out of 10000")
    
    dropout.eval()
    out_eval = dropout(x)
    assert np.allclose(out_eval.data, x.data), "Dropout in eval mode should not change input"
    print("  Eval mode: all elements preserved - OK")
    
    print("Dropout layer: PASSED\n")


def test_loss_functions():
    print("Testing loss functions...")
    
    mse = MSELoss()
    pred = Tensor([1, 2, 3], requires_grad=True)
    target = Tensor([2, 3, 4])
    
    loss_mse = mse(pred, target)
    expected_mse = np.mean([1, 1, 1])
    assert np.allclose(loss_mse.data, expected_mse), f"MSE loss failed: {loss_mse.data}"
    print(f"  MSE Loss: {loss_mse.data} (expected: {expected_mse}) - OK")
    
    ce = CrossEntropyLoss()
    logits = Tensor([[2, 1, 0], [0, 1, 2]], requires_grad=True)
    labels = Tensor([0, 2])
    
    loss_ce = ce(logits, labels)
    assert loss_ce.data > 0, "CrossEntropy loss should be positive"
    print(f"  CrossEntropy Loss: {loss_ce.data:.4f} - OK")
    
    print("Loss functions: PASSED\n")


def test_sgd_optimizer():
    print("Testing SGD optimizer...")
    
    x = Tensor([2.0], requires_grad=True)
    optimizer = SGD([x], lr=0.1)
    
    for _ in range(10):
        optimizer.zero_grad()
        y = x * x
        y.backward()
        optimizer.step()
    
    assert x.data[0] < 0.5, f"SGD should minimize x^2, but x={x.data[0]}"
    print(f"  After 10 steps minimizing x^2: x = {x.data[0]:.4f}")
    
    optimizer_momentum = SGD([Tensor([2.0], requires_grad=True)], lr=0.1, momentum=0.9)
    print("  SGD with momentum: OK")
    
    print("SGD optimizer: PASSED\n")


def test_dataloader():
    print("Testing DataLoader...")
    
    data = np.random.randn(100, 10)
    targets = np.random.randint(0, 5, 100)
    
    dataset = TensorDataset(data, targets)
    assert len(dataset) == 100, f"Dataset length {len(dataset)} != 100"
    print(f"  Dataset length: {len(dataset)} - OK")
    
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=False)
    num_batches = len(dataloader)
    expected_batches = (100 + 32 - 1) // 32
    assert num_batches == expected_batches, f"Number of batches {num_batches} != {expected_batches}"
    print(f"  Number of batches: {num_batches} - OK")
    
    for batch_X, batch_y in dataloader:
        assert batch_X.shape[0] == batch_y.shape[0], "Batch X and y sizes don't match"
        assert batch_X.shape[1] == 10, "Batch X feature dimension wrong"
        break
    print("  Batch iteration: OK")
    
    dataloader_drop = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)
    assert len(dataloader_drop) == 3, f"With drop_last, expected 3 batches, got {len(dataloader_drop)}"
    print("  Drop_last: OK")
    
    print("DataLoader: PASSED\n")


def test_sequential_and_training():
    print("Testing Sequential model and training loop...")
    
    np.random.seed(42)
    
    X = np.random.randn(100, 5)
    y = np.random.randint(0, 3, 100)
    
    model = Sequential(
        Linear(5, 10),
        ReLU(),
        Dropout(0.1),
        Linear(10, 3)
    )
    
    print(f"  Model: {model}")
    
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    initial_loss = None
    final_loss = None
    
    for epoch in range(20):
        total_loss = 0.0
        num_batches = 0
        
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        if epoch == 0:
            initial_loss = avg_loss
        if epoch == 19:
            final_loss = avg_loss
    
    assert final_loss < initial_loss, f"Loss should decrease: initial={initial_loss:.4f}, final={final_loss:.4f}"
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss: {final_loss:.4f}")
    print("  Loss decreased: OK")
    
    model.eval()
    output = model(Tensor(X[:5]))
    assert output.shape == (5, 3), f"Eval output shape {output.shape} != (5, 3)"
    print("  Eval mode: OK")
    
    print("Sequential model and training: PASSED\n")


def test_l2_regularization():
    print("Testing L2 regularization...")
    
    model = Sequential(
        Linear(5, 10),
        ReLU(),
        Linear(10, 3)
    )
    
    model.set_l2_regularization(0.001)
    reg_loss = model.l2_regularization_loss()
    assert reg_loss > 0, "L2 regularization loss should be positive"
    print(f"  L2 regularization loss: {reg_loss:.6f} - OK")
    
    print("L2 regularization: PASSED\n")


def main():
    print("=" * 60)
    print("Testing Deep Learning Framework")
    print("=" * 60 + "\n")
    
    try:
        test_tensor_basic()
        test_tensor_autograd()
        test_tensor_matmul()
        test_linear_layer()
        test_activations()
        test_dropout()
        test_loss_functions()
        test_sgd_optimizer()
        test_dataloader()
        test_sequential_and_training()
        test_l2_regularization()
        
        print("=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)
        return True
        
    except AssertionError as e:
        print(f"\nTEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
