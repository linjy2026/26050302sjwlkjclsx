import numpy as np
from ..core.tensor import Tensor
from ..core.module import Module


class ReLU(Module):
    def __init__(self, inplace: bool = False):
        super().__init__()
        self.inplace = inplace
    
    def forward(self, x: Tensor) -> Tensor:
        result_data = np.maximum(0, x.data)
        result = Tensor(result_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x]
            def _backward():
                mask = (x.data > 0).astype(np.float64)
                grad_self = result.grad * mask
                if x.grad is None:
                    x.grad = grad_self.copy()
                else:
                    x.grad += grad_self
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return f"ReLU(inplace={self.inplace})"


class Sigmoid(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: Tensor) -> Tensor:
        exp_val = np.exp(-x.data)
        result_data = 1 / (1 + exp_val)
        result = Tensor(result_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x]
            def _backward():
                sigmoid_val = result_data
                grad_self = result.grad * sigmoid_val * (1 - sigmoid_val)
                if x.grad is None:
                    x.grad = grad_self.copy()
                else:
                    x.grad += grad_self
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return "Sigmoid()"


class Tanh(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: Tensor) -> Tensor:
        result_data = np.tanh(x.data)
        result = Tensor(result_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x]
            def _backward():
                tanh_val = result_data
                grad_self = result.grad * (1 - tanh_val ** 2)
                if x.grad is None:
                    x.grad = grad_self.copy()
                else:
                    x.grad += grad_self
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return "Tanh()"


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01, inplace: bool = False):
        super().__init__()
        self.negative_slope = negative_slope
        self.inplace = inplace
    
    def forward(self, x: Tensor) -> Tensor:
        result_data = np.where(x.data > 0, x.data, self.negative_slope * x.data)
        result = Tensor(result_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x]
            def _backward():
                mask = (x.data > 0).astype(np.float64)
                grad_self = result.grad * (mask + self.negative_slope * (1 - mask))
                if x.grad is None:
                    x.grad = grad_self.copy()
                else:
                    x.grad += grad_self
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return f"LeakyReLU(negative_slope={self.negative_slope}, inplace={self.inplace})"


class Softmax(Module):
    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim
    
    def forward(self, x: Tensor) -> Tensor:
        x_data = x.data - np.max(x.data, axis=self.dim, keepdims=True)
        exp_x = np.exp(x_data)
        result_data = exp_x / np.sum(exp_x, axis=self.dim, keepdims=True)
        
        result = Tensor(result_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x]
            def _backward():
                softmax_val = result_data
                grad_output = result.grad
                
                sum_dy_softmax = np.sum(grad_output * softmax_val, axis=self.dim, keepdims=True)
                grad_self = softmax_val * (grad_output - sum_dy_softmax)
                
                if x.grad is None:
                    x.grad = grad_self.copy()
                else:
                    x.grad += grad_self
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return f"Softmax(dim={self.dim})"
