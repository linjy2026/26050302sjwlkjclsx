import numpy as np
from typing import Any, Tuple, Optional


EPS = 1e-10
CLIP_MIN = -1e20
CLIP_MAX = 1e20


def _safe_divide(a: np.ndarray, b: np.ndarray, eps: float = EPS) -> np.ndarray:
    b_safe = np.where(np.abs(b) < eps, np.sign(b) * eps, b)
    return a / b_safe


def _safe_log(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    x_safe = np.clip(x, eps, None)
    return np.log(x_safe)


def _safe_exp(x: np.ndarray, clip_max: float = 80.0) -> np.ndarray:
    x_safe = np.clip(x, -clip_max, clip_max)
    return np.exp(x_safe)


def _check_nan_inf(x: np.ndarray, name: str = "array"):
    if np.any(np.isnan(x)):
        raise RuntimeError(f"NaN detected in {name}")
    if np.any(np.isinf(x)):
        raise RuntimeError(f"Inf detected in {name}")


def _unbroadcast_grad(grad: np.ndarray, original_shape: Tuple[int, ...]) -> np.ndarray:
    grad_shape = grad.shape
    orig_shape = original_shape
    
    if grad_shape == orig_shape:
        return grad.copy()
    
    ndims_added = len(grad_shape) - len(orig_shape)
    result = grad.copy()
    
    for _ in range(ndims_added):
        result = np.sum(result, axis=0)
    
    if result.ndim > 0:
        axes_to_sum = []
        for i, (g_dim, o_dim) in enumerate(zip(result.shape, orig_shape)):
            if o_dim == 1 and g_dim != 1:
                axes_to_sum.append(i)
        
        if axes_to_sum:
            for axis in reversed(axes_to_sum):
                result = np.sum(result, axis=axis, keepdims=True)
    
    return result


class _NoGradContext:
    _is_grad_enabled = True
    
    def __enter__(self):
        self._prev = _NoGradContext._is_grad_enabled
        _NoGradContext._is_grad_enabled = False
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        _NoGradContext._is_grad_enabled = self._prev
        return False


class _EnableGradContext:
    def __enter__(self):
        self._prev = _NoGradContext._is_grad_enabled
        _NoGradContext._is_grad_enabled = True
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        _NoGradContext._is_grad_enabled = self._prev
        return False


def no_grad():
    return _NoGradContext()


def enable_grad():
    return _EnableGradContext()


def is_grad_enabled():
    return _NoGradContext._is_grad_enabled


def set_grad_enabled(mode: bool):
    _NoGradContext._is_grad_enabled = mode


class Tensor:
    _enable_nan_check = False
    _grad_history: list = []
    
    def __init__(self, data: Any, requires_grad: bool = False, is_parameter: bool = False):
        if isinstance(data, np.ndarray):
            self.data = data.astype(np.float64)
        else:
            self.data = np.array(data, dtype=np.float64)
        
        if self._enable_nan_check:
            _check_nan_inf(self.data, "Tensor data")
        
        if not _NoGradContext._is_grad_enabled and not is_parameter:
            requires_grad = False
        
        self.requires_grad = requires_grad
        self.is_parameter = is_parameter
        self.grad: Optional[np.ndarray] = None
        self._backward_fn = None
        self._prev_tensors = []
        self._grad_fn = None
        self._requires_grad_backup = requires_grad
    
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape
    
    @property
    def ndim(self) -> int:
        return self.data.ndim
    
    @property
    def size(self) -> int:
        return self.data.size
    
    def __repr__(self) -> str:
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"
    
    def detach(self) -> 'Tensor':
        return Tensor(self.data.copy(), requires_grad=False, is_parameter=False)
    
    def retain_grad(self):
        pass
    
    def __add__(self, other: 'Tensor') -> 'Tensor':
        if isinstance(other, Tensor):
            result_data = self.data + other.data
            if self._enable_nan_check:
                _check_nan_inf(result_data, "add result")
            
            result = Tensor(result_data, requires_grad=(self.requires_grad or other.requires_grad))
            if result.requires_grad:
                result._prev_tensors = [self, other]
                self_shape = self.shape
                other_shape = other.shape
                def _backward():
                    if self.requires_grad:
                        grad_self = _unbroadcast_grad(result.grad, self_shape)
                        if self.grad is None:
                            self.grad = grad_self
                        else:
                            self.grad += grad_self
                    if other.requires_grad:
                        grad_other = _unbroadcast_grad(result.grad, other_shape)
                        if other.grad is None:
                            other.grad = grad_other
                        else:
                            other.grad += grad_other
                result._backward_fn = _backward
        else:
            result_data = self.data + other
            if self._enable_nan_check:
                _check_nan_inf(result_data, "add scalar result")
            
            result = Tensor(result_data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                def _backward():
                    if self.grad is None:
                        self.grad = result.grad.copy()
                    else:
                        self.grad += result.grad
                result._backward_fn = _backward
        return result
    
    def __sub__(self, other: 'Tensor') -> 'Tensor':
        if isinstance(other, Tensor):
            result_data = self.data - other.data
            if self._enable_nan_check:
                _check_nan_inf(result_data, "sub result")
            
            result = Tensor(result_data, requires_grad=(self.requires_grad or other.requires_grad))
            if result.requires_grad:
                result._prev_tensors = [self, other]
                self_shape = self.shape
                other_shape = other.shape
                def _backward():
                    if self.requires_grad:
                        grad_self = _unbroadcast_grad(result.grad, self_shape)
                        if self.grad is None:
                            self.grad = grad_self
                        else:
                            self.grad += grad_self
                    if other.requires_grad:
                        grad_other = -_unbroadcast_grad(result.grad, other_shape)
                        if other.grad is None:
                            other.grad = grad_other
                        else:
                            other.grad += grad_other
                result._backward_fn = _backward
        else:
            result_data = self.data - other
            if self._enable_nan_check:
                _check_nan_inf(result_data, "sub scalar result")
            
            result = Tensor(result_data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                def _backward():
                    if self.grad is None:
                        self.grad = result.grad.copy()
                    else:
                        self.grad += result.grad
                result._backward_fn = _backward
        return result
    
    def __mul__(self, other: 'Tensor') -> 'Tensor':
        if isinstance(other, Tensor):
            result_data = self.data * other.data
            if self._enable_nan_check:
                _check_nan_inf(result_data, "mul result")
            
            result = Tensor(result_data, requires_grad=(self.requires_grad or other.requires_grad))
            if result.requires_grad:
                result._prev_tensors = [self, other]
                self_data = self.data
                other_data = other.data
                self_shape = self.shape
                other_shape = other.shape
                def _backward():
                    if self.requires_grad:
                        grad_self_val = result.grad * other_data
                        grad_self = _unbroadcast_grad(grad_self_val, self_shape)
                        if self.grad is None:
                            self.grad = grad_self
                        else:
                            self.grad += grad_self
                    if other.requires_grad:
                        grad_other_val = result.grad * self_data
                        grad_other = _unbroadcast_grad(grad_other_val, other_shape)
                        if other.grad is None:
                            other.grad = grad_other
                        else:
                            other.grad += grad_other
                result._backward_fn = _backward
        else:
            result_data = self.data * other
            if self._enable_nan_check:
                _check_nan_inf(result_data, "mul scalar result")
            
            result = Tensor(result_data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                def _backward():
                    grad_self = result.grad * other
                    if self.grad is None:
                        self.grad = grad_self.copy()
                    else:
                        self.grad += grad_self
                result._backward_fn = _backward
        return result
    
    def __truediv__(self, other: 'Tensor') -> 'Tensor':
        if isinstance(other, Tensor):
            result_data = _safe_divide(self.data, other.data)
            if self._enable_nan_check:
                _check_nan_inf(result_data, "div result")
            
            result = Tensor(result_data, requires_grad=(self.requires_grad or other.requires_grad))
            if result.requires_grad:
                result._prev_tensors = [self, other]
                self_data = self.data
                other_data = other.data
                self_shape = self.shape
                other_shape = other.shape
                def _backward():
                    if self.requires_grad:
                        grad_self_val = _safe_divide(result.grad, other_data)
                        grad_self = _unbroadcast_grad(grad_self_val, self_shape)
                        if self.grad is None:
                            self.grad = grad_self
                        else:
                            self.grad += grad_self
                    if other.requires_grad:
                        grad_other_val = -result.grad * self_data / (other_data ** 2 + EPS)
                        grad_other = _unbroadcast_grad(grad_other_val, other_shape)
                        if other.grad is None:
                            other.grad = grad_other
                        else:
                            other.grad += grad_other
                result._backward_fn = _backward
        else:
            result_data = self.data / (other + EPS) if other == 0 else self.data / other
            if self._enable_nan_check:
                _check_nan_inf(result_data, "div scalar result")
            
            result = Tensor(result_data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                def _backward():
                    grad_self = result.grad / (other + EPS) if other == 0 else result.grad / other
                    if self.grad is None:
                        self.grad = grad_self.copy()
                    else:
                        self.grad += grad_self
                result._backward_fn = _backward
        return result
    
    def __radd__(self, other: Any) -> 'Tensor':
        return self + other
    
    def __rmul__(self, other: Any) -> 'Tensor':
        return self * other
    
    def __rsub__(self, other: Any) -> 'Tensor':
        if isinstance(other, Tensor):
            return other - self
        else:
            result_data = other - self.data
            if self._enable_nan_check:
                _check_nan_inf(result_data, "rsub scalar result")
            
            result = Tensor(result_data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                self_shape = self.shape
                def _backward():
                    grad_self = -_unbroadcast_grad(result.grad, self_shape)
                    if self.grad is None:
                        self.grad = grad_self
                    else:
                        self.grad += grad_self
                result._backward_fn = _backward
            return result
    
    def __rtruediv__(self, other: Any) -> 'Tensor':
        if isinstance(other, Tensor):
            return other / self
        else:
            result_data = _safe_divide(other, self.data)
            if self._enable_nan_check:
                _check_nan_inf(result_data, "rdiv scalar result")
            
            result = Tensor(result_data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                self_data = self.data
                self_shape = self.shape
                def _backward():
                    grad_self_val = -result.grad * other / (self_data ** 2 + EPS)
                    grad_self = _unbroadcast_grad(grad_self_val, self_shape)
                    if self.grad is None:
                        self.grad = grad_self
                    else:
                        self.grad += grad_self
                result._backward_fn = _backward
            return result
    
    def __neg__(self) -> 'Tensor':
        result = Tensor(-self.data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            def _backward():
                grad_self = -result.grad
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def __matmul__(self, other: 'Tensor') -> 'Tensor':
        if not isinstance(other, Tensor):
            other = Tensor(other)
        
        result_data = self.data @ other.data
        if self._enable_nan_check:
            _check_nan_inf(result_data, "matmul result")
        
        result = Tensor(result_data, requires_grad=(self.requires_grad or other.requires_grad))
        if result.requires_grad:
            result._prev_tensors = [self, other]
            self_data = self.data
            other_data = other.data
            def _backward():
                if self.requires_grad:
                    grad_self = result.grad @ other_data.T
                    if self.grad is None:
                        self.grad = grad_self.copy()
                    else:
                        self.grad += grad_self
                if other.requires_grad:
                    grad_other = self_data.T @ result.grad
                    if other.grad is None:
                        other.grad = grad_other.copy()
                    else:
                        other.grad += grad_other
            result._backward_fn = _backward
        return result
    
    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> 'Tensor':
        result_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        if self._enable_nan_check:
            _check_nan_inf(result_data, "sum result")
        
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_shape = self.shape
            def _backward():
                grad_self = np.ones_like(self.data) * result.grad
                if axis is not None and not keepdims:
                    grad_self = np.expand_dims(result.grad, axis=axis)
                    grad_self = np.broadcast_to(grad_self, self_shape).copy()
                if self.grad is None:
                    self.grad = grad_self
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def mean(self, axis: Optional[int] = None, keepdims: bool = False) -> 'Tensor':
        n = np.prod(self.data.shape) if axis is None else self.data.shape[axis]
        result_data = np.mean(self.data, axis=axis, keepdims=keepdims)
        if self._enable_nan_check:
            _check_nan_inf(result_data, "mean result")
        
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_shape = self.shape
            def _backward():
                grad_self = np.ones_like(self.data) * (result.grad / n)
                if axis is not None and not keepdims:
                    grad_self = np.expand_dims(result.grad / n, axis=axis)
                    grad_self = np.broadcast_to(grad_self, self_shape).copy()
                if self.grad is None:
                    self.grad = grad_self
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def reshape(self, *shape) -> 'Tensor':
        result_data = self.data.reshape(*shape)
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_shape = self.shape
            def _backward():
                grad_self = result.grad.reshape(self_shape)
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def T(self) -> 'Tensor':
        result = Tensor(self.data.T, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            def _backward():
                grad_self = result.grad.T
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def clip(self, min_val: float, max_val: float) -> 'Tensor':
        result_data = np.clip(self.data, min_val, max_val)
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_data = self.data
            def _backward():
                mask = (self_data > min_val) & (self_data < max_val)
                grad_self = result.grad * mask
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def log(self) -> 'Tensor':
        result_data = _safe_log(self.data)
        if self._enable_nan_check:
            _check_nan_inf(result_data, "log result")
        
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_data = self.data
            def _backward():
                grad_self = result.grad / (self_data + EPS)
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def exp(self) -> 'Tensor':
        result_data = _safe_exp(self.data)
        if self._enable_nan_check:
            _check_nan_inf(result_data, "exp result")
        
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            def _backward():
                grad_self = result.grad * result.data
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def pow(self, power: float) -> 'Tensor':
        result_data = np.power(self.data, power)
        if self._enable_nan_check:
            _check_nan_inf(result_data, "pow result")
        
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_data = self.data
            def _backward():
                grad_self = result.grad * power * np.power(self_data, power - 1)
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def __pow__(self, power: float) -> 'Tensor':
        return self.pow(power)
    
    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> 'Tensor':
        result_data = np.max(self.data, axis=axis, keepdims=keepdims)
        result = Tensor(result_data, requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_data = self.data
            def _backward():
                if axis is None:
                    max_val = np.max(self_data)
                    mask = (self_data == max_val)
                    grad_self = result.grad * mask / np.sum(mask)
                else:
                    if keepdims:
                        max_vals = result.data
                    else:
                        max_vals = np.expand_dims(result.data, axis=axis)
                    mask = (self_data == max_vals)
                    grad_self = result.grad[..., np.newaxis] * mask / np.sum(mask, axis=axis, keepdims=True)
                if self.grad is None:
                    self.grad = grad_self
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def argmax(self, axis: Optional[int] = None) -> np.ndarray:
        return np.argmax(self.data, axis=axis)
    
    def zeros_like(self) -> 'Tensor':
        return Tensor(np.zeros_like(self.data), requires_grad=False)
    
    def ones_like(self) -> 'Tensor':
        return Tensor(np.ones_like(self.data), requires_grad=False)
    
    def backward(self, grad: Optional[np.ndarray] = None):
        if grad is None:
            grad = np.ones_like(self.data)
        self.grad = grad
        
        if self._enable_nan_check:
            _check_nan_inf(self.grad, "initial gradient")
        
        topo_order = []
        visited = set()
        
        def build_topo(tensor):
            if id(tensor) not in visited:
                visited.add(id(tensor))
                for prev in tensor._prev_tensors:
                    build_topo(prev)
                topo_order.append(tensor)
        
        build_topo(self)
        
        for tensor in reversed(topo_order):
            if tensor._backward_fn is not None:
                tensor._backward_fn()
                
                if self._enable_nan_check and tensor.grad is not None:
                    _check_nan_inf(tensor.grad, f"gradient after backward")
    
    def zero_grad(self, set_to_none: bool = False):
        if set_to_none:
            self.grad = None
            self._prev_tensors = []
            self._backward_fn = None
        else:
            self.grad = None
            self._prev_tensors = []
            self._backward_fn = None
    
    def clear_computation_graph(self):
        self.grad = None
        self._backward_fn = None
        self._prev_tensors = []
    
    def has_nan(self) -> bool:
        return np.any(np.isnan(self.data))
    
    def has_inf(self) -> bool:
        return np.any(np.isinf(self.data))
    
    def clamp(self, min_val: float = -1e6, max_val: float = 1e6) -> 'Tensor':
        self.data = np.clip(self.data, min_val, max_val)
        return self


def zeros(shape: Tuple[int, ...], requires_grad: bool = False) -> Tensor:
    return Tensor(np.zeros(shape), requires_grad=requires_grad)


def ones(shape: Tuple[int, ...], requires_grad: bool = False) -> Tensor:
    return Tensor(np.ones(shape), requires_grad=requires_grad)


def randn(shape: Tuple[int, ...], requires_grad: bool = False) -> Tensor:
    return Tensor(np.random.randn(*shape), requires_grad=requires_grad)


def rand(shape: Tuple[int, ...], requires_grad: bool = False) -> Tensor:
    return Tensor(np.random.rand(*shape), requires_grad=requires_grad)


def uniform(low: float, high: float, shape: Tuple[int, ...], requires_grad: bool = False) -> Tensor:
    return Tensor(np.random.uniform(low, high, shape), requires_grad=requires_grad)


def enable_nan_check(enable: bool = True):
    Tensor._enable_nan_check = enable


def disable_nan_check():
    Tensor._enable_nan_check = False


def clear_all_computation_graphs():
    import gc
    gc.collect()


def memory_stats():
    import sys
    import gc
    
    total_tensors = 0
    total_params = 0
    total_data_bytes = 0
    
    for obj in gc.get_objects():
        if isinstance(obj, Tensor):
            total_tensors += 1
            if obj.is_parameter:
                total_params += 1
            if obj.data is not None:
                total_data_bytes += obj.data.nbytes
    
    return {
        'total_tensors': total_tensors,
        'total_parameters': total_params,
        'total_data_bytes': total_data_bytes,
        'total_data_mb': total_data_bytes / (1024 * 1024)
    }
