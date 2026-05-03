import numpy as np
from ..core.tensor import Tensor
from ..core.module import Module


class Dropout(Module):
    def __init__(self, p: float = 0.5, inplace: bool = False):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError(f"Dropout probability should be between 0 and 1, got {p}")
        self.p = p
        self.inplace = inplace
        self._mask: np.ndarray = None
    
    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.p > 0:
            mask = (np.random.rand(*x.data.shape) > self.p).astype(np.float64)
            
            scale = 1.0 / (1 - self.p) if self.p < 1 else 1.0
            result_data = x.data * mask * scale
            
            result = Tensor(result_data, requires_grad=x.requires_grad)
            self._mask = mask
            
            if x.requires_grad:
                result._prev_tensors = [x]
                def _backward():
                    grad_self = result.grad * self._mask * scale
                    if x.grad is None:
                        x.grad = grad_self.copy()
                    else:
                        x.grad += grad_self
                result._backward_fn = _backward
            
            return result
        else:
            result = Tensor(x.data.copy(), requires_grad=x.requires_grad)
            if x.requires_grad:
                result._prev_tensors = [x]
                def _backward():
                    if x.grad is None:
                        x.grad = result.grad.copy()
                    else:
                        x.grad += result.grad
                result._backward_fn = _backward
            return result
    
    def __repr__(self) -> str:
        return f"Dropout(p={self.p}, inplace={self.inplace})"
    
    def state_dict(self):
        state = super().state_dict()
        state.update({
            'p': self.p,
            'inplace': self.inplace
        })
        return state


class Dropout2d(Module):
    def __init__(self, p: float = 0.5, inplace: bool = False):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError(f"Dropout probability should be between 0 and 1, got {p}")
        self.p = p
        self.inplace = inplace
        self._mask: np.ndarray = None
    
    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.p > 0:
            if x.ndim != 4:
                raise ValueError(f"Dropout2d expects 4D input (N, C, H, W), got {x.ndim}D")
            
            batch_size, channels = x.data.shape[0], x.data.shape[1]
            mask_shape = (batch_size, channels, 1, 1)
            mask = (np.random.rand(*mask_shape) > self.p).astype(np.float64)
            
            scale = 1.0 / (1 - self.p) if self.p < 1 else 1.0
            result_data = x.data * mask * scale
            
            result = Tensor(result_data, requires_grad=x.requires_grad)
            self._mask = mask
            
            if x.requires_grad:
                result._prev_tensors = [x]
                def _backward():
                    grad_self = result.grad * self._mask * scale
                    if x.grad is None:
                        x.grad = grad_self.copy()
                    else:
                        x.grad += grad_self
                result._backward_fn = _backward
            
            return result
        else:
            result = Tensor(x.data.copy(), requires_grad=x.requires_grad)
            if x.requires_grad:
                result._prev_tensors = [x]
                def _backward():
                    if x.grad is None:
                        x.grad = result.grad.copy()
                    else:
                        x.grad += result.grad
                result._backward_fn = _backward
            return result
    
    def __repr__(self) -> str:
        return f"Dropout2d(p={self.p}, inplace={self.inplace})"
