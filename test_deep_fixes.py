import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
np.random.seed(42)

passed_tests = 0
failed_tests = 0

def test_passed(name):
    global passed_tests
    passed_tests += 1
    print(f"  [OK] {name}")

def test_failed(name, error):
    global failed_tests
    failed_tests += 1
    print(f"  [FAIL] {name}: {error}")

print("=" * 70)
print("Deep Fixes Verification Test Suite")
print("=" * 70)

print("\n" + "-" * 50)
print("Test 1: Gradient Clipping (梯度裁剪)")
print("-" * 50)

try:
    from deep_framework.core.tensor import Tensor
    from deep_framework.core.optim import clip_grad_norm_, clip_grad_value_
    
    params = [Tensor(np.random.randn(10, 10), requires_grad=True) for _ in range(3)]
    for p in params:
        p.grad = np.ones_like(p.data) * 10.0
    
    total_norm_before = np.sqrt(sum(np.sum(p.grad ** 2) for p in params))
    clipped_norm = clip_grad_norm_(params, max_norm=1.0)
    total_norm_after = np.sqrt(sum(np.sum(p.grad ** 2) for p in params))
    
    assert total_norm_after <= 1.01, f"Norm not clipped: {total_norm_after} > 1.0"
    assert clipped_norm > 1.0, f"Original norm should be > 1.0: {clipped_norm}"
    test_passed("clip_grad_norm_ clips gradients correctly")
    
    for p in params:
        p.grad = np.array([-5.0, -3.0, 0.0, 3.0, 5.0])
    params_1d = [Tensor(np.array([1.0]), requires_grad=True)]
    params_1d[0].grad = np.array([-5.0, -3.0, 0.0, 3.0, 5.0])
    clip_grad_value_(params_1d, clip_value=2.0)
    assert np.max(params_1d[0].grad) == 2.0, f"Max grad should be 2.0, got {np.max(params_1d[0].grad)}"
    assert np.min(params_1d[0].grad) == -2.0, f"Min grad should be -2.0, got {np.min(params_1d[0].grad)}"
    test_passed("clip_grad_value_ clips gradients by value")
    
except Exception as e:
    test_failed("Gradient clipping", str(e))

print("\n" + "-" * 50)
print("Test 2: Learning Rate Schedulers (学习率调度器)")
print("-" * 50)

try:
    from deep_framework.core.tensor import Tensor
    from deep_framework.core.optim import SGD, StepLR, ExponentialLR, ReduceLROnPlateau
    from deep_framework.layers.linear import Linear
    from deep_framework.core.module import Sequential
    
    model = Sequential(Linear(10, 5))
    optimizer = SGD(model.parameters(), lr=0.1)
    
    scheduler = StepLR(optimizer, step_size=2, gamma=0.5)
    initial_lr = optimizer.lr
    
    scheduler.step()
    assert optimizer.lr == initial_lr, f"LR after step 0 should be {initial_lr}, got {optimizer.lr}"
    
    scheduler.step()
    scheduler.step()
    expected_lr = initial_lr * 0.5
    assert abs(optimizer.lr - expected_lr) < 1e-10, f"LR after step 2 should be {expected_lr}, got {optimizer.lr}"
    test_passed("StepLR decays learning rate at step intervals")
    
    model2 = Sequential(Linear(10, 5))
    optimizer2 = SGD(model2.parameters(), lr=1.0)
    scheduler2 = ExponentialLR(optimizer2, gamma=0.9)
    
    assert optimizer2.lr == 1.0, f"Initial LR should be 1.0, got {optimizer2.lr}"
    scheduler2.step()
    assert optimizer2.lr == 1.0, f"LR after first step should be 1.0 (gamma^0), got {optimizer2.lr}"
    scheduler2.step()
    assert abs(optimizer2.lr - 0.9) < 1e-10, f"LR after second step should be 0.9, got {optimizer2.lr}"
    test_passed("ExponentialLR decays exponentially")
    
    scheduler3 = ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    optimizer.lr = 1.0
    
    for i in range(3):
        scheduler3.step(1.0 - i * 0.1)
    lr_before = optimizer.lr
    scheduler3.step(1.0)
    scheduler3.step(1.0)
    scheduler3.step(1.0)
    assert optimizer.lr < lr_before, "ReduceLROnPlateau should reduce LR on plateau"
    test_passed("ReduceLROnPlateau reduces LR on plateau")
    
except Exception as e:
    test_failed("Learning rate schedulers", str(e))

print("\n" + "-" * 50)
print("Test 3: Parameter Initialization (参数初始化)")
print("-" * 50)

try:
    from deep_framework.layers.linear import Initializer
    
    np.random.seed(42)
    shape = (100, 100)
    
    xavier_uniform = Initializer.xavier_uniform(shape)
    expected_limit = np.sqrt(6.0 / (100 + 100))
    assert np.max(np.abs(xavier_uniform)) <= expected_limit * 1.01, "Xavier uniform out of bounds"
    assert np.abs(np.mean(xavier_uniform)) < 0.05, f"Xavier uniform mean should be near 0, got {np.mean(xavier_uniform)}"
    test_passed("Xavier uniform initialization")
    
    xavier_normal = Initializer.xavier_normal(shape)
    expected_std = np.sqrt(2.0 / (100 + 100))
    actual_std = np.std(xavier_normal)
    assert abs(actual_std - expected_std) < 0.02, f"Xavier normal std: expected ~{expected_std:.3f}, got {actual_std:.3f}"
    test_passed("Xavier normal initialization")
    
    kaiming_uniform = Initializer.kaiming_uniform(shape, gain=np.sqrt(2))
    expected_limit_he = np.sqrt(3.0 / 100) * np.sqrt(2)
    assert np.max(np.abs(kaiming_uniform)) <= expected_limit_he * 1.1, "He uniform out of bounds"
    test_passed("Kaiming (He) uniform initialization for ReLU")
    
    kaiming_normal = Initializer.kaiming_normal(shape, gain=np.sqrt(2))
    expected_std_he = np.sqrt(1.0 / 100) * np.sqrt(2)
    actual_std_he = np.std(kaiming_normal)
    assert abs(actual_std_he - expected_std_he) < 0.03, f"He normal std: expected ~{expected_std_he:.3f}, got {actual_std_he:.3f}"
    test_passed("Kaiming (He) normal initialization for ReLU")
    
except Exception as e:
    test_failed("Parameter initialization", str(e))

print("\n" + "-" * 50)
print("Test 4: Gradient Checking (梯度检查)")
print("-" * 50)

try:
    from deep_framework.utils.debug import grad_check
    from deep_framework.layers.linear import Linear
    from deep_framework.layers.activation import ReLU
    from deep_framework.core.module import Sequential
    from deep_framework.core.tensor import Tensor
    
    model = Sequential(
        Linear(5, 3, initialization='xavier_uniform'),
        ReLU(),
        Linear(3, 2, initialization='xavier_uniform')
    )
    
    inputs = Tensor(np.random.randn(2, 5))
    target = Tensor(np.array([0, 1]))
    
    from deep_framework.core.loss import CrossEntropyLoss
    criterion = CrossEntropyLoss()
    
    passed = grad_check(model, inputs, target, criterion, epsilon=1e-5, tolerance=1e-3, verbose=False)
    assert passed, "Gradient check failed"
    test_passed("Numerical gradient check passes for simple network")
    
except Exception as e:
    test_failed("Gradient checking", str(e))

print("\n" + "-" * 50)
print("Test 5: no_grad() Context Manager (推理模式)")
print("-" * 50)

try:
    from deep_framework.core.tensor import Tensor, no_grad, enable_grad, is_grad_enabled
    
    assert is_grad_enabled() == True, "Grad should be enabled by default"
    
    x1 = Tensor([1.0, 2.0], requires_grad=True)
    assert x1.requires_grad == True, "Parameter requires_grad should be True"
    
    with no_grad():
        assert is_grad_enabled() == False, "Grad should be disabled in no_grad context"
        x2 = Tensor([3.0, 4.0], requires_grad=True)
        assert x2.requires_grad == False, "New tensor in no_grad should not require grad"
        
        y = x2 * 2
        assert y.requires_grad == False, "Computation in no_grad should not require grad"
        test_passed("no_grad disables gradient tracking for new tensors")
    
    assert is_grad_enabled() == True, "Grad should be re-enabled after no_grad"
    
    x3 = Tensor([5.0, 6.0], requires_grad=True)
    assert x3.requires_grad == True, "Grad should be re-enabled"
    test_passed("no_grad context correctly restores gradient tracking")
    
    x_param = Tensor([1.0], requires_grad=True, is_parameter=True)
    with no_grad():
        assert x_param.requires_grad == True, "Parameters should keep requires_grad in no_grad"
    test_passed("Parameters maintain requires_grad in no_grad context")
    
except Exception as e:
    test_failed("no_grad context manager", str(e))

print("\n" + "-" * 50)
print("Test 6: Memory Management (内存管理)")
print("-" * 50)

try:
    from deep_framework.core.tensor import Tensor, clear_all_computation_graphs, memory_stats
    
    x = Tensor(np.random.randn(100, 100), requires_grad=True)
    y = x * 2 + 1
    z = y.sum()
    
    assert len(x._prev_tensors) == 0
    assert len(y._prev_tensors) > 0 or len(z._prev_tensors) > 0
    
    z.backward()
    x.zero_grad(set_to_none=True)
    
    assert x.grad is None
    test_passed("zero_grad with set_to_none clears gradients")
    
    stats = memory_stats()
    assert 'total_tensors' in stats
    assert 'total_data_mb' in stats
    test_passed("memory_stats returns valid statistics")
    
except Exception as e:
    test_failed("Memory management", str(e))

print("\n" + "-" * 50)
print("Test 7: Numerical Stability (数值稳定性)")
print("-" * 50)

try:
    from deep_framework.core.tensor import Tensor, EPS
    from deep_framework.core.loss import BCELoss, CrossEntropyLoss
    
    loss_fn = BCELoss()
    
    input_near_zero = Tensor([[0.0001, 0.9999]], requires_grad=True)
    target = Tensor([[0.0, 1.0]])
    
    loss = loss_fn(input_near_zero, target)
    assert not np.isnan(loss.data), "BCELoss should not produce NaN for near-boundary inputs"
    test_passed("BCELoss handles near-boundary probabilities without NaN")
    
    input_large = Tensor([[1000.0, 0.0, 0.0]], requires_grad=True)
    target_class = Tensor([0])
    loss_ce = CrossEntropyLoss()
    loss = loss_ce(input_large, target_class)
    assert not np.isnan(loss.data), "CrossEntropyLoss should not produce NaN for large inputs"
    assert not np.isinf(loss.data), "CrossEntropyLoss should not produce Inf for large inputs"
    test_passed("CrossEntropyLoss handles large logits without overflow")
    
    x = Tensor([-1000.0], requires_grad=True)
    exp_x = x.exp()
    assert not np.isinf(exp_x.data), "exp should be clipped to avoid Inf"
    test_passed("Safe exp operation prevents overflow")
    
    x_zero = Tensor([0.0])
    log_x = x_zero.log()
    assert not np.isinf(log_x.data), "log(0) should be clipped"
    test_passed("Safe log operation prevents -Inf")
    
except Exception as e:
    test_failed("Numerical stability", str(e))

print("\n" + "-" * 50)
print("Test 8: Dropout Train/Eval Mode (Dropout训练/推理模式)")
print("-" * 50)

try:
    from deep_framework.layers.dropout import Dropout
    from deep_framework.core.tensor import Tensor
    
    dropout = Dropout(p=0.5)
    x = Tensor(np.ones((100, 100)))
    
    dropout.train()
    assert dropout.training == True
    
    y_train = dropout(x)
    num_zeros_train = np.sum(y_train.data == 0)
    assert num_zeros_train > 0, "Dropout should drop some units in train mode"
    
    dropout.eval()
    assert dropout.training == False
    
    y_eval = dropout(x)
    num_zeros_eval = np.sum(y_eval.data == 0)
    assert num_zeros_eval == 0, "Dropout should not drop units in eval mode"
    assert np.all(y_eval.data == 1.0), "Eval mode output should equal input"
    test_passed("Dropout correctly distinguishes train/eval mode")
    
    from deep_framework.core.module import Sequential
    from deep_framework.layers.linear import Linear
    from deep_framework.layers.activation import ReLU
    
    model = Sequential(
        Linear(10, 20),
        ReLU(),
        Dropout(0.5),
        Linear(20, 10)
    )
    
    assert model.training == True
    
    model.eval()
    assert model.training == False
    for layer in model._layers:
        if hasattr(layer, 'training'):
            assert layer.training == False, f"Layer {layer} should be in eval mode"
    test_passed("Module.eval() recursively sets all submodules to eval mode")
    
    model.train()
    assert model.training == True
    for layer in model._layers:
        if hasattr(layer, 'training'):
            assert layer.training == True, f"Layer {layer} should be in train mode"
    test_passed("Module.train() recursively sets all submodules to train mode")
    
except Exception as e:
    test_failed("Dropout train/eval mode", str(e))

print("\n" + "-" * 50)
print("Test 9: Adam Optimizer (Adam优化器)")
print("-" * 50)

try:
    from deep_framework.core.optim import Adam
    from deep_framework.layers.linear import Linear
    from deep_framework.core.module import Sequential
    from deep_framework.core.tensor import Tensor
    from deep_framework.core.loss import MSELoss
    
    model = Sequential(Linear(5, 3), Linear(3, 2))
    optimizer = Adam(model.parameters(), lr=0.01, betas=(0.9, 0.999))
    
    criterion = MSELoss()
    x = Tensor(np.random.randn(4, 5))
    y = Tensor(np.random.randn(4, 2))
    
    initial_params = [p.data.copy() for p in model.parameters()]
    
    outputs = model(x)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    
    for i, p in enumerate(model.parameters()):
        assert not np.allclose(p.data, initial_params[i]), f"Parameter {i} should have changed"
    test_passed("Adam optimizer updates parameters")
    
    for param_id, state in optimizer._state.items():
        assert 'step' in state, "Adam state should have 'step'"
        assert 'exp_avg' in state, "Adam state should have 'exp_avg'"
        assert 'exp_avg_sq' in state, "Adam state should have 'exp_avg_sq'"
    test_passed("Adam optimizer maintains proper state")
    
except Exception as e:
    test_failed("Adam optimizer", str(e))

print("\n" + "-" * 50)
print("Test 10: NaN/Inf Detection (NaN/Inf检测)")
print("-" * 50)

try:
    from deep_framework.core.tensor import Tensor, enable_nan_check, disable_nan_check
    from deep_framework.utils.debug import check_nan_inf, check_model_gradients
    
    x_normal = Tensor([1.0, 2.0, 3.0])
    result = check_nan_inf(x_normal, "normal tensor")
    assert result == True, "Normal tensor should pass check_nan_inf"
    test_passed("check_nan_inf passes for normal tensors")
    
    from deep_framework.layers.linear import Linear
    from deep_framework.core.module import Sequential
    from deep_framework.core.tensor import Tensor
    
    model = Sequential(Linear(5, 3))
    x = Tensor(np.random.randn(2, 5))
    from deep_framework.core.loss import MSELoss
    criterion = MSELoss()
    
    outputs = model(x)
    loss = criterion(outputs, Tensor(np.random.randn(2, 3)))
    loss.backward()
    
    result = check_model_gradients(model)
    assert result == True, "Normal gradients should pass check"
    test_passed("check_model_gradients passes for normal gradients")
    
    x_has_nan = Tensor([1.0, np.nan, 3.0])
    assert x_has_nan.has_nan() == True, "has_nan should detect NaN"
    test_passed("Tensor.has_nan() detects NaN values")
    
    x_has_inf = Tensor([1.0, np.inf, 3.0])
    assert x_has_inf.has_inf() == True, "has_inf should detect Inf"
    test_passed("Tensor.has_inf() detects Inf values")
    
except Exception as e:
    test_failed("NaN/Inf detection", str(e))

print("\n" + "-" * 50)
print("Test 11: SGD with Momentum (带动量的SGD)")
print("-" * 50)

try:
    from deep_framework.core.optim import SGD
    from deep_framework.layers.linear import Linear
    from deep_framework.core.module import Sequential
    from deep_framework.core.tensor import Tensor
    from deep_framework.core.loss import MSELoss
    
    model = Sequential(Linear(3, 2))
    optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9)
    
    x = Tensor(np.random.randn(4, 3))
    y = Tensor(np.random.randn(4, 2))
    criterion = MSELoss()
    
    initial_grad = None
    for _ in range(3):
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        
        if initial_grad is None:
            initial_grad = [p.grad.copy() if p.grad is not None else None for p in model.parameters()]
        
        optimizer.step()
    
    for param_id, state in optimizer._state.items():
        assert state is not None, "Momentum SGD should maintain state"
    test_passed("SGD with momentum maintains velocity state")
    
except Exception as e:
    test_failed("SGD with momentum", str(e))

print("\n" + "-" * 50)
print("Test 12: BatchNorm1d (批归一化)")
print("-" * 50)

try:
    from deep_framework.layers.normalization import BatchNorm1d
    from deep_framework.core.tensor import Tensor
    
    bn = BatchNorm1d(num_features=5)
    
    x = Tensor(np.random.randn(10, 5))
    
    bn.train()
    y_train = bn(x)
    
    train_mean = np.mean(y_train.data, axis=0)
    train_var = np.var(y_train.data, axis=0)
    
    assert np.allclose(train_mean, 0.0, atol=0.1), f"BatchNorm train mean should be ~0, got {train_mean}"
    assert np.allclose(train_var, 1.0, atol=0.2), f"BatchNorm train var should be ~1, got {train_var}"
    test_passed("BatchNorm1d normalizes batch statistics in train mode")
    
    bn.eval()
    y_eval = bn(x)
    
    assert not np.allclose(y_eval.data, y_train.data), "BatchNorm eval should use running stats"
    test_passed("BatchNorm1d uses different statistics in eval mode")
    
    state = bn.state_dict()
    assert 'running_mean' in state, "state_dict should contain running_mean"
    assert 'running_var' in state, "state_dict should contain running_var"
    test_passed("BatchNorm1d properly saves running statistics in state_dict")
    
except Exception as e:
    test_failed("BatchNorm1d", str(e))

print("\n" + "=" * 70)
print("TEST SUMMARY")
print("=" * 70)
print(f"  Passed: {passed_tests}")
print(f"  Failed: {failed_tests}")
print(f"  Total:  {passed_tests + failed_tests}")

if failed_tests == 0:
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)
    sys.exit(0)
else:
    print("\n" + "=" * 70)
    print("SOME TESTS FAILED!")
    print("=" * 70)
    sys.exit(1)
