import numpy as np
from typing import Optional, Callable, Tuple, List
from ..core.tensor import Tensor
from ..core.module import Module


def grad_check(model: Module,
               inputs: Tuple[Tensor, ...],
               target: Optional[Tensor] = None,
               loss_fn: Optional[Callable] = None,
               epsilon: float = 1e-5,
               tolerance: float = 1e-4,
               verbose: bool = True) -> bool:
    if isinstance(inputs, Tensor):
        inputs = (inputs,)
    
    original_params = []
    for param in model.parameters():
        original_params.append(param.data.copy())
    
    model.eval()
    
    all_passed = True
    grad_details = []
    
    params_with_grad = [p for p in model.parameters()]
    
    for i, param in enumerate(params_with_grad):
        if not param.requires_grad:
            continue
        
        numerical_grads = np.zeros_like(param.data)
        
        it = np.nditer(param.data, flags=['multi_index'])
        count = 0
        max_checks = min(100, param.data.size)
        
        while not it.finished and count < max_checks:
            idx = it.multi_index
            
            original_val = param.data[idx]
            
            param.data[idx] = original_val + epsilon
            
            outputs_plus = model(*inputs)
            if loss_fn is not None and target is not None:
                loss_plus = loss_fn(outputs_plus, target)
                val_plus = loss_plus.data
            else:
                val_plus = np.sum(outputs_plus.data)
            
            param.data[idx] = original_val - epsilon
            
            outputs_minus = model(*inputs)
            if loss_fn is not None and target is not None:
                loss_minus = loss_fn(outputs_minus, target)
                val_minus = loss_minus.data
            else:
                val_minus = np.sum(outputs_minus.data)
            
            numerical_grads[idx] = (val_plus - val_minus) / (2 * epsilon)
            
            param.data[idx] = original_val
            
            it.iternext()
            count += 1
        
        for p in model.parameters():
            p.grad = None
        
        model.zero_grad()
        
        outputs = model(*inputs)
        if loss_fn is not None and target is not None:
            loss = loss_fn(outputs, target)
            loss.backward()
        else:
            total = outputs.sum()
            total.backward()
        
        if param.grad is not None:
            analytical_grads = param.grad.copy()
            
            mask = numerical_grads != 0
            if np.any(mask):
                diff = np.abs(numerical_grads[mask] - analytical_grads[mask])
                denom = np.maximum(np.abs(numerical_grads[mask]), np.abs(analytical_grads[mask]))
                rel_error = np.max(diff / (denom + 1e-8))
                
                abs_error = np.max(np.abs(numerical_grads - analytical_grads))
                
                passed = rel_error < tolerance or abs_error < 1e-5
                
                if not passed:
                    all_passed = False
                
                grad_details.append({
                    'param_idx': i,
                    'param_shape': param.shape,
                    'rel_error': rel_error,
                    'abs_error': abs_error,
                    'passed': passed
                })
                
                if verbose:
                    status = "PASS" if passed else "FAIL"
                    print(f"  Param {i} (shape {param.shape}): rel_error={rel_error:.2e}, abs_error={abs_error:.2e} [{status}]")
    
    for i, param in enumerate(model.parameters()):
        param.data = original_params[i].copy()
        param.grad = None
    
    if verbose:
        print("\n" + "=" * 60)
        if all_passed:
            print("GRADIENT CHECK: ALL PASSED")
        else:
            print("GRADIENT CHECK: SOME FAILED")
        print("=" * 60)
    
    return all_passed


def check_nan_inf(tensor: Tensor, name: str = "tensor") -> bool:
    has_nan = np.any(np.isnan(tensor.data))
    has_inf = np.any(np.isinf(tensor.data))
    
    if has_nan:
        print(f"[WARNING] {name} contains NaN values!")
    if has_inf:
        print(f"[WARNING] {name} contains Inf values!")
    
    return not (has_nan or has_inf)


def check_model_gradients(model: Module) -> bool:
    all_ok = True
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_nan = np.any(np.isnan(param.grad))
            has_inf = np.any(np.isinf(param.grad))
            
            if has_nan or has_inf:
                print(f"[WARNING] Gradient for '{name}' contains NaN/Inf!")
                all_ok = False
    
    return all_ok


def clip_gradients(model: Module, max_norm: float, norm_type: float = 2.0) -> float:
    from ..core.optim import clip_grad_norm_
    params = [p for p in model.parameters() if p.grad is not None]
    return clip_grad_norm_(params, max_norm, norm_type)


def detect_gradient_explosion(model: Module, threshold: float = 1e3) -> bool:
    total_norm = 0.0
    
    for param in model.parameters():
        if param.grad is None:
            continue
        
        grad_norm = np.linalg.norm(param.grad)
        total_norm += grad_norm ** 2
    
    total_norm = np.sqrt(total_norm)
    
    if total_norm > threshold:
        print(f"[WARNING] Gradient explosion detected! Total norm: {total_norm}")
        return True
    
    return False


class GradientMonitor:
    def __init__(self, model: Module):
        self.model = model
        self.grad_history: List[dict] = []
        self.param_history: List[dict] = []
    
    def record_gradients(self, step: int):
        grad_stats = {'step': step}
        
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_mean = np.mean(param.grad)
                grad_std = np.std(param.grad)
                grad_max = np.max(np.abs(param.grad))
                
                grad_stats[name] = {
                    'mean': grad_mean,
                    'std': grad_std,
                    'max_abs': grad_max
                }
        
        self.grad_history.append(grad_stats)
    
    def record_params(self, step: int):
        param_stats = {'step': step}
        
        for name, param in self.model.named_parameters():
            param_mean = np.mean(param.data)
            param_std = np.std(param.data)
            param_max = np.max(np.abs(param.data))
            
            param_stats[name] = {
                'mean': param_mean,
                'std': param_std,
                'max_abs': param_max
            }
        
        self.param_history.append(param_stats)
    
    def get_stats(self):
        return {
            'gradients': self.grad_history,
            'parameters': self.param_history
        }
