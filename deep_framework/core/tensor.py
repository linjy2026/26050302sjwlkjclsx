import numpy as np
from typing import Any, Tuple, Optional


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


class Tensor:
    def __init__(self, data: Any, requires_grad: bool = False, is_parameter: bool = False):
        if isinstance(data, np.ndarray):
            self.data = data.astype(np.float64)
        else:
            self.data = np.array(data, dtype=np.float64)
        
        self.requires_grad = requires_grad
        self.is_parameter = is_parameter
        self.grad: Optional[np.ndarray] = None
        self._backward_fn = None
        self._prev_tensors = []
        self._grad_fn = None
    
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
    
    def __add__(self, other: 'Tensor') -> 'Tensor':
        if isinstance(other, Tensor):
            result = Tensor(self.data + other.data, requires_grad=(self.requires_grad or other.requires_grad))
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
            result = Tensor(self.data + other, requires_grad=self.requires_grad)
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
            result = Tensor(self.data - other.data, requires_grad=(self.requires_grad or other.requires_grad))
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
            result = Tensor(self.data - other, requires_grad=self.requires_grad)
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
            result = Tensor(self.data * other.data, requires_grad=(self.requires_grad or other.requires_grad))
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
            result = Tensor(self.data * other, requires_grad=self.requires_grad)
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
            result = Tensor(self.data / other.data, requires_grad=(self.requires_grad or other.requires_grad))
            if result.requires_grad:
                result._prev_tensors = [self, other]
                self_data = self.data
                other_data = other.data
                self_shape = self.shape
                other_shape = other.shape
                def _backward():
                    if self.requires_grad:
                        grad_self_val = result.grad / other_data
                        grad_self = _unbroadcast_grad(grad_self_val, self_shape)
                        if self.grad is None:
                            self.grad = grad_self
                        else:
                            self.grad += grad_self
                    if other.requires_grad:
                        grad_other_val = -result.grad * self_data / (other_data ** 2)
                        grad_other = _unbroadcast_grad(grad_other_val, other_shape)
                        if other.grad is None:
                            other.grad = grad_other
                        else:
                            other.grad += grad_other
                result._backward_fn = _backward
        else:
            result = Tensor(self.data / other, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                def _backward():
                    grad_self = result.grad / other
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
            result = Tensor(other - self.data, requires_grad=self.requires_grad)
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
            result = Tensor(other / self.data, requires_grad=self.requires_grad)
            if result.requires_grad:
                result._prev_tensors = [self]
                self_data = self.data
                self_shape = self.shape
                def _backward():
                    grad_self_val = -result.grad * other / (self_data ** 2)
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
        result = Tensor(self.data @ other.data, requires_grad=(self.requires_grad or other.requires_grad))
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
        result = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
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
        result = Tensor(np.mean(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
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
        result = Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad)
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
        result = Tensor(np.clip(self.data, min_val, max_val), requires_grad=self.requires_grad)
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
        result = Tensor(np.log(self.data + 1e-10), requires_grad=self.requires_grad)
        if result.requires_grad:
            result._prev_tensors = [self]
            self_data = self.data
            def _backward():
                grad_self = result.grad / (self_data + 1e-10)
                if self.grad is None:
                    self.grad = grad_self.copy()
                else:
                    self.grad += grad_self
            result._backward_fn = _backward
        return result
    
    def exp(self) -> 'Tensor':
        result = Tensor(np.exp(self.data), requires_grad=self.requires_grad)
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
        result = Tensor(np.power(self.data, power), requires_grad=self.requires_grad)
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
        result = Tensor(np.max(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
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
    
    def zero_grad(self):
        self.grad = None
        self._prev_tensors = []
        self._backward_fn = None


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
