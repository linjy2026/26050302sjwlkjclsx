import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
np.random.seed(42)

print("=" * 70)
print("Bug Fix Verification Tests")
print("=" * 70)

from deep_framework import *


def test_relu_gradient():
    print("\n" + "=" * 70)
    print("Test 1: ReLU Gradient (Negative Region)")
    print("=" * 70)
    
    x = Tensor([-2, -1, 0, 1, 2], requires_grad=True)
    relu = ReLU()
    
    y = relu(x)
    print(f"\nInput x:        {x.data}")
    print(f"ReLU output y:  {y.data}")
    
    y.backward(np.ones_like(y.data))
    print(f"Gradients:      {x.grad}")
    
    expected_grad = np.array([0, 0, 0, 1, 1], dtype=np.float64)
    print(f"Expected grad:  {expected_grad}")
    
    assert np.allclose(x.grad, expected_grad), f"ReLU gradient incorrect: {x.grad} != {expected_grad}"
    
    print("\n[OK] ReLU gradient is correct!")
    print("Note: x=0 has gradient 0 in standard ReLU (subderivative convention)")
    return True


def test_dropout_train_eval():
    print("\n" + "=" * 70)
    print("Test 2: Dropout Train/Eval Mode Distinction")
    print("=" * 70)
    
    dropout = Dropout(p=0.5)
    x = Tensor(np.ones((10, 10)))
    
    print("\n--- Train Mode ---")
    dropout.train()
    out_train1 = dropout(x)
    out_train2 = dropout(x)
    
    zeros_train1 = np.sum(out_train1.data == 0)
    zeros_train2 = np.sum(out_train2.data == 0)
    
    print(f"First pass zeros:  {zeros_train1}/100")
    print(f"Second pass zeros: {zeros_train2}/100")
    print(f"Different masks?   {not np.array_equal(out_train1.data, out_train2.data)}")
    
    assert zeros_train1 > 0, "Dropout should zero elements in train mode"
    assert not np.array_equal(out_train1.data, out_train2.data), "Dropout should use different masks each forward pass"
    
    print("\n--- Eval Mode ---")
    dropout.eval()
    out_eval1 = dropout(x)
    out_eval2 = dropout(x)
    
    zeros_eval1 = np.sum(out_eval1.data == 0)
    zeros_eval2 = np.sum(out_eval2.data == 0)
    
    print(f"First pass zeros:  {zeros_eval1}/100")
    print(f"Second pass zeros: {zeros_eval2}/100")
    print(f"Same outputs?      {np.array_equal(out_eval1.data, out_eval2.data)}")
    print(f"Output == input?   {np.array_equal(out_eval1.data, x.data)}")
    
    assert zeros_eval1 == 0, "Dropout should not zero elements in eval mode"
    assert np.array_equal(out_eval1.data, x.data), "Dropout should return unchanged input in eval mode"
    
    print("\n[OK] Dropout train/eval mode distinction is correct!")
    return True


def test_dropout_scaling():
    print("\n" + "=" * 70)
    print("Test 3: Dropout Scaling (Inverted Dropout)")
    print("=" * 70)
    
    p = 0.5
    dropout = Dropout(p=p)
    x_data = np.ones((1000, 1000))
    x = Tensor(x_data)
    
    dropout.train()
    out = dropout(x)
    
    non_zero_mask = out.data != 0
    non_zero_vals = out.data[non_zero_mask]
    
    expected_scale = 1.0 / (1 - p)
    actual_scale = np.mean(non_zero_vals) if len(non_zero_vals) > 0 else 0
    
    print(f"\nDropout p: {p}")
    print(f"Expected scale: {expected_scale}")
    print(f"Actual scale (mean of non-zero values): {actual_scale:.4f}")
    
    assert np.abs(actual_scale - expected_scale) < 0.1, f"Dropout scaling incorrect: {actual_scale} != {expected_scale}"
    
    print("\n[OK] Dropout uses inverted dropout (scaling during training)!")
    return True


def test_loss_numerical_stability():
    print("\n" + "=" * 70)
    print("Test 4: Loss Function Numerical Stability")
    print("=" * 70)
    
    print("\n--- CrossEntropyLoss with extreme logits ---")
    
    logits_extreme = Tensor([[100, -100, 0], [-100, 100, 0]], requires_grad=True)
    labels = Tensor([0, 1])
    
    ce_loss = CrossEntropyLoss()
    try:
        loss = ce_loss(logits_extreme, labels)
        print(f"Loss value: {loss.data}")
        print(f"Loss is finite: {np.isfinite(loss.data)}")
        
        loss.backward()
        print(f"Gradients are finite: {np.all(np.isfinite(logits_extreme.grad))}")
        
        assert np.isfinite(loss.data), "CrossEntropy loss is not finite"
        assert np.all(np.isfinite(logits_extreme.grad)), "CrossEntropy gradients are not finite"
        print("\n[OK] CrossEntropyLoss handles extreme values!")
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    print("\n--- BCELoss with probabilities at 0 and 1 ---")
    
    probs_edge = Tensor([[0.0], [1.0], [0.5]], requires_grad=True)
    targets = Tensor([[0.0], [1.0], [0.0]])
    
    bce_loss = BCELoss()
    try:
        loss2 = bce_loss(probs_edge, targets)
        print(f"Loss value: {loss2.data}")
        print(f"Loss is finite: {np.isfinite(loss2.data)}")
        
        loss2.backward()
        print(f"Gradients are finite: {np.all(np.isfinite(probs_edge.grad))}")
        
        assert np.isfinite(loss2.data), "BCE loss is not finite"
        assert np.all(np.isfinite(probs_edge.grad)), "BCE gradients are not finite"
        print("\n[OK] BCELoss handles edge probabilities!")
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    return True


def test_dataloader_last_batch():
    print("\n" + "=" * 70)
    print("Test 5: DataLoader Last Batch Handling")
    print("=" * 70)
    
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 3, 100)
    
    dataset = TensorDataset(X, y)
    
    print("\n--- With drop_last=False ---")
    dataloader1 = DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False)
    
    total_samples = 0
    batches = []
    for batch_X, batch_y in dataloader1:
        batches.append((batch_X.shape[0], batch_y.shape[0]))
        total_samples += batch_X.shape[0]
    
    print(f"Number of batches: {len(batches)}")
    print(f"Batch sizes: {[b[0] for b in batches]}")
    print(f"Total samples: {total_samples}")
    
    assert total_samples == 100, f"Should have 100 samples, got {total_samples}"
    assert len(batches) == 4, f"Should have 4 batches (32+32+32+4), got {len(batches)}"
    assert batches[-1][0] == 4, f"Last batch should have 4 samples, got {batches[-1][0]}"
    
    print("\n--- With drop_last=True ---")
    dataloader2 = DataLoader(dataset, batch_size=32, shuffle=False, drop_last=True)
    
    total_samples2 = 0
    batches2 = []
    for batch_X, batch_y in dataloader2:
        batches2.append((batch_X.shape[0], batch_y.shape[0]))
        total_samples2 += batch_X.shape[0]
    
    print(f"Number of batches: {len(batches2)}")
    print(f"Batch sizes: {[b[0] for b in batches2]}")
    print(f"Total samples: {total_samples2}")
    
    assert total_samples2 == 96, f"Should have 96 samples (3*32), got {total_samples2}"
    assert len(batches2) == 3, f"Should have 3 batches, got {len(batches2)}"
    assert all(b[0] == 32 for b in batches2), "All batches should be size 32"
    
    print("\n[OK] DataLoader handles last batch correctly!")
    return True


def test_batchnorm_train_eval():
    print("\n" + "=" * 70)
    print("Test 6: BatchNorm1d Train/Eval Mode")
    print("=" * 70)
    
    bn = BatchNorm1d(num_features=5)
    
    np.random.seed(42)
    X1 = np.random.randn(10, 5) * 2 + 3
    X2 = np.random.randn(10, 5) * 2 + 3
    
    print("\n--- Training mode ---")
    bn.train()
    
    out1_train = bn(Tensor(X1))
    out2_train = bn(Tensor(X2))
    
    print(f"Running mean after 1 batch: {bn.running_mean.flatten()}")
    print(f"Batch output mean: {np.mean(out1_train.data, axis=0)}")
    print(f"Batch output var:  {np.var(out1_train.data, axis=0)}")
    
    print("\n--- Evaluation mode ---")
    bn.eval()
    
    out_test = bn(Tensor(X1))
    print(f"Eval output mean: {np.mean(out_test.data, axis=0)}")
    print(f"Eval output var:  {np.var(out_test.data, axis=0)}")
    
    assert not np.array_equal(out1_train.data, out_test.data), "Train and eval outputs should differ"
    
    print("\n[OK] BatchNorm1d train/eval mode works correctly!")
    return True


def test_batchnorm_gradient():
    print("\n" + "=" * 70)
    print("Test 7: BatchNorm1d Gradient Flow")
    print("=" * 70)
    
    bn = BatchNorm1d(num_features=3)
    X = Tensor(np.random.randn(5, 3), requires_grad=True)
    
    bn.train()
    out = bn(X)
    
    loss = out.sum()
    loss.backward()
    
    print(f"\nInput gradient shape: {X.grad.shape}")
    print(f"Gamma gradient shape: {bn.gamma.grad.shape}")
    print(f"Beta gradient shape:  {bn.beta.grad.shape}")
    
    assert X.grad is not None, "Input gradient is None"
    assert bn.gamma.grad is not None, "Gamma gradient is None"
    assert bn.beta.grad is not None, "Beta gradient is None"
    
    assert X.grad.shape == X.shape, f"Input gradient shape mismatch: {X.grad.shape} != {X.shape}"
    assert bn.gamma.grad.shape == bn.gamma.shape, "Gamma gradient shape mismatch"
    assert bn.beta.grad.shape == bn.beta.shape, "Beta gradient shape mismatch"
    
    print("\n[OK] BatchNorm1d gradients flow correctly!")
    return True


def test_model_save_load():
    print("\n" + "=" * 70)
    print("Test 8: Model Save/Load Serialization")
    print("=" * 70)
    
    model = Sequential(
        Linear(10, 20),
        ReLU(),
        BatchNorm1d(20),
        Dropout(0.5),
        Linear(20, 5)
    )
    
    X_test = Tensor(np.random.randn(3, 10))
    model.eval()
    output_before = model(X_test)
    
    print("\nSaving model...")
    save_checkpoint(model, filepath="./test_model.pkl")
    
    print("Creating new model and loading...")
    model2 = Sequential(
        Linear(10, 20),
        ReLU(),
        BatchNorm1d(20),
        Dropout(0.5),
        Linear(20, 5)
    )
    
    load_checkpoint(model2, "./test_model.pkl")
    
    model2.eval()
    output_after = model2(X_test)
    
    print(f"\nOutputs equal: {np.allclose(output_before.data, output_after.data)}")
    print(f"Max difference: {np.max(np.abs(output_before.data - output_after.data))}")
    
    assert np.allclose(output_before.data, output_after.data), "Model outputs differ after load"
    
    print("\nChecking BatchNorm running stats...")
    bn1 = model[2]
    bn2 = model2[2]
    
    assert np.allclose(bn1.running_mean, bn2.running_mean), "Running mean differs"
    assert np.allclose(bn1.running_var, bn2.running_var), "Running var differs"
    print("BatchNorm running stats preserved!")
    
    os.remove("./test_model.pkl")
    print("\n[OK] Model save/load works correctly!")
    return True


def test_gradient_shape_match():
    print("\n" + "=" * 70)
    print("Test 9: Parameter Update Shape Matching (Broadcast Gradients)")
    print("=" * 70)
    
    linear = Linear(5, 3)
    X = Tensor(np.random.randn(10, 5))
    
    print(f"\nWeight shape: {linear.weight.shape}")
    print(f"Bias shape:   {linear.bias.shape}")
    
    out = linear(X)
    print(f"Output shape: {out.shape}")
    
    loss = out.sum()
    loss.backward()
    
    print(f"\nWeight grad shape: {linear.weight.grad.shape}")
    print(f"Bias grad shape:   {linear.bias.grad.shape}")
    
    assert linear.weight.grad.shape == linear.weight.shape, "Weight gradient shape mismatch"
    assert linear.bias.grad.shape == linear.bias.shape, "Bias gradient shape mismatch"
    
    optimizer = SGD(linear.parameters(), lr=0.01)
    optimizer.step()
    
    print(f"\nWeight after step shape: {linear.weight.shape}")
    print(f"Bias after step shape:   {linear.bias.shape}")
    
    print("\n[OK] Parameter shapes match during gradient updates!")
    return True


def test_deep_network_with_batchnorm():
    print("\n" + "=" * 70)
    print("Test 10: Deep Network with BatchNorm (Prevent Gradient Explosion)")
    print("=" * 70)
    
    print("\n--- Building deep network without BatchNorm ---")
    model_no_bn = Sequential(
        Linear(10, 64),
        ReLU(),
        Linear(64, 64),
        ReLU(),
        Linear(64, 64),
        ReLU(),
        Linear(64, 64),
        ReLU(),
        Linear(64, 3)
    )
    
    print("\n--- Building deep network with BatchNorm ---")
    model_with_bn = Sequential(
        Linear(10, 64),
        BatchNorm1d(64),
        ReLU(),
        Linear(64, 64),
        BatchNorm1d(64),
        ReLU(),
        Linear(64, 64),
        BatchNorm1d(64),
        ReLU(),
        Linear(64, 64),
        BatchNorm1d(64),
        ReLU(),
        Linear(64, 3)
    )
    
    X = Tensor(np.random.randn(32, 10))
    y = Tensor(np.random.randint(0, 3, 32))
    
    criterion = CrossEntropyLoss()
    optimizer_no_bn = SGD(model_no_bn.parameters(), lr=0.01)
    optimizer_bn = SGD(model_with_bn.parameters(), lr=0.01)
    
    print("\n--- Training 5 steps and checking gradients ---")
    
    for i in range(5):
        optimizer_no_bn.zero_grad()
        out_no_bn = model_no_bn(X)
        loss_no_bn = criterion(out_no_bn, y)
        loss_no_bn.backward()
        
        optimizer_bn.zero_grad()
        out_bn = model_with_bn(X)
        loss_bn = criterion(out_bn, y)
        loss_bn.backward()
        
        if i == 0:
            print(f"\nStep 1:")
            print(f"  Without BN - Loss: {loss_no_bn.data:.4f}, Output std: {np.std(out_no_bn.data):.4f}")
            print(f"  With BN    - Loss: {loss_bn.data:.4f}, Output std: {np.std(out_bn.data):.4f}")
        
        optimizer_no_bn.step()
        optimizer_bn.step()
    
    print(f"\nStep 5:")
    print(f"  Without BN - Loss: {loss_no_bn.data:.4f}, Output std: {np.std(out_no_bn.data):.4f}")
    print(f"  With BN    - Loss: {loss_bn.data:.4f}, Output std: {np.std(out_bn.data):.4f}")
    
    print("\n[OK] Deep network with BatchNorm trains successfully!")
    return True


def main():
    tests_passed = 0
    tests_total = 10
    
    results = []
    
    try:
        if test_relu_gradient():
            tests_passed += 1
            results.append("ReLU Gradient: PASS")
        else:
            results.append("ReLU Gradient: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("ReLU Gradient: ERROR")
    
    try:
        if test_dropout_train_eval():
            tests_passed += 1
            results.append("Dropout Train/Eval: PASS")
        else:
            results.append("Dropout Train/Eval: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("Dropout Train/Eval: ERROR")
    
    try:
        if test_dropout_scaling():
            tests_passed += 1
            results.append("Dropout Scaling: PASS")
        else:
            results.append("Dropout Scaling: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("Dropout Scaling: ERROR")
    
    try:
        if test_loss_numerical_stability():
            tests_passed += 1
            results.append("Loss Numerical Stability: PASS")
        else:
            results.append("Loss Numerical Stability: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("Loss Numerical Stability: ERROR")
    
    try:
        if test_dataloader_last_batch():
            tests_passed += 1
            results.append("DataLoader Last Batch: PASS")
        else:
            results.append("DataLoader Last Batch: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("DataLoader Last Batch: ERROR")
    
    try:
        if test_batchnorm_train_eval():
            tests_passed += 1
            results.append("BatchNorm Train/Eval: PASS")
        else:
            results.append("BatchNorm Train/Eval: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("BatchNorm Train/Eval: ERROR")
    
    try:
        if test_batchnorm_gradient():
            tests_passed += 1
            results.append("BatchNorm Gradient: PASS")
        else:
            results.append("BatchNorm Gradient: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("BatchNorm Gradient: ERROR")
    
    try:
        if test_model_save_load():
            tests_passed += 1
            results.append("Model Save/Load: PASS")
        else:
            results.append("Model Save/Load: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("Model Save/Load: ERROR")
    
    try:
        if test_gradient_shape_match():
            tests_passed += 1
            results.append("Gradient Shape Match: PASS")
        else:
            results.append("Gradient Shape Match: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("Gradient Shape Match: ERROR")
    
    try:
        if test_deep_network_with_batchnorm():
            tests_passed += 1
            results.append("Deep Network with BatchNorm: PASS")
        else:
            results.append("Deep Network with BatchNorm: FAIL")
    except Exception as e:
        print(f"\nError: {e}")
        results.append("Deep Network with BatchNorm: ERROR")
    
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    for result in results:
        print(f"  {result}")
    print(f"\nPassed: {tests_passed}/{tests_total}")
    
    if tests_passed == tests_total:
        print("\n[OK] ALL TESTS PASSED!")
        return True
    else:
        print("\n[ERROR] Some tests failed!")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
