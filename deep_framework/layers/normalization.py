import numpy as np
from typing import Dict, Tuple, Any
from ..core.tensor import Tensor
from ..core.module import Module


class BatchNorm1d(Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        
        self.gamma = Tensor(np.ones((1, num_features)), requires_grad=True, is_parameter=True)
        self.beta = Tensor(np.zeros((1, num_features)), requires_grad=True, is_parameter=True)
        
        self.running_mean = np.zeros((1, num_features), dtype=np.float64)
        self.running_var = np.ones((1, num_features), dtype=np.float64)
        self.num_batches_tracked = 0
    
    def forward(self, x: Tensor) -> Tensor:
        x_data = x.data
        
        if x_data.ndim != 2:
            raise ValueError(f"BatchNorm1d expects 2D input (N, C), got {x_data.ndim}D")
        
        if self.training:
            batch_mean = np.mean(x_data, axis=0, keepdims=True)
            batch_var = np.var(x_data, axis=0, keepdims=True)
            
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            self.num_batches_tracked += 1
            
            x_normalized = (x_data - batch_mean) / np.sqrt(batch_var + self.eps)
            
            normalized_data = x_normalized
            mean_val = batch_mean
            var_val = batch_var
            is_training = True
        else:
            x_normalized = (x_data - self.running_mean) / np.sqrt(self.running_var + self.eps)
            
            normalized_data = x_normalized
            mean_val = self.running_mean
            var_val = self.running_var
            is_training = False
        
        output_data = self.gamma.data * x_normalized + self.beta.data
        
        result = Tensor(output_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x, self.gamma, self.beta]
            
            gamma_data = self.gamma.data
            eps = self.eps
            
            def _backward():
                grad_output = result.grad
                
                if self.gamma.requires_grad:
                    grad_gamma = np.sum(grad_output * normalized_data, axis=0, keepdims=True)
                    if self.gamma.grad is None:
                        self.gamma.grad = grad_gamma.copy()
                    else:
                        self.gamma.grad += grad_gamma
                
                if self.beta.requires_grad:
                    grad_beta = np.sum(grad_output, axis=0, keepdims=True)
                    if self.beta.grad is None:
                        self.beta.grad = grad_beta.copy()
                    else:
                        self.beta.grad += grad_beta
                
                if x.requires_grad:
                    batch_size = x_data.shape[0]
                    
                    if is_training:
                        grad_normalized = grad_output * gamma_data
                        
                        grad_var = np.sum(grad_normalized * (x_data - mean_val), axis=0, keepdims=True)
                        grad_var = grad_var * (-0.5) * np.power(var_val + eps, -1.5)
                        
                        grad_mean = np.sum(grad_normalized * (-1.0 / np.sqrt(var_val + eps)), axis=0, keepdims=True)
                        grad_mean = grad_mean + grad_var * np.sum(-2 * (x_data - mean_val), axis=0, keepdims=True) / batch_size
                        
                        grad_input = grad_normalized / np.sqrt(var_val + eps)
                        grad_input = grad_input + grad_var * 2 * (x_data - mean_val) / batch_size
                        grad_input = grad_input + grad_mean / batch_size
                    else:
                        inv_std = 1.0 / np.sqrt(self.running_var + eps)
                        grad_input = grad_output * gamma_data * inv_std
                    
                    if x.grad is None:
                        x.grad = grad_input.copy()
                    else:
                        x.grad += grad_input
            
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return f"BatchNorm1d(num_features={self.num_features}, eps={self.eps}, momentum={self.momentum})"
    
    def state_dict(self) -> Dict:
        state = super().state_dict()
        state.update({
            'num_features': self.num_features,
            'eps': self.eps,
            'momentum': self.momentum,
            'running_mean': self.running_mean.copy(),
            'running_var': self.running_var.copy(),
            'num_batches_tracked': self.num_batches_tracked
        })
        return state
    
    def load_state_dict(self, state_dict: Dict):
        super().load_state_dict(state_dict)
        if 'num_features' in state_dict:
            self.num_features = state_dict['num_features']
        if 'eps' in state_dict:
            self.eps = state_dict['eps']
        if 'momentum' in state_dict:
            self.momentum = state_dict['momentum']
        if 'running_mean' in state_dict:
            self.running_mean = state_dict['running_mean'].copy()
        if 'running_var' in state_dict:
            self.running_var = state_dict['running_var'].copy()
        if 'num_batches_tracked' in state_dict:
            self.num_batches_tracked = state_dict['num_batches_tracked']


class LayerNorm(Module):
    def __init__(self, normalized_shape: Tuple[int, ...], eps: float = 1e-05):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        
        self.gamma = Tensor(np.ones(normalized_shape), requires_grad=True, is_parameter=True)
        self.beta = Tensor(np.zeros(normalized_shape), requires_grad=True, is_parameter=True)
    
    def forward(self, x: Tensor) -> Tensor:
        x_data = x.data
        
        normalized_ndim = len(self.normalized_shape)
        normalized_dims = tuple(range(-normalized_ndim, 0))
        
        mean = np.mean(x_data, axis=normalized_dims, keepdims=True)
        var = np.var(x_data, axis=normalized_dims, keepdims=True)
        
        x_normalized = (x_data - mean) / np.sqrt(var + self.eps)
        output_data = self.gamma.data * x_normalized + self.beta.data
        
        result = Tensor(output_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            result._prev_tensors = [x, self.gamma, self.beta]
            gamma_data = self.gamma.data
            eps = self.eps
            
            def _backward():
                grad_output = result.grad
                
                if self.gamma.requires_grad:
                    grad_gamma = np.sum(grad_output * x_normalized, 
                                       axis=tuple(range(len(x_data.shape) - normalized_ndim)),
                                       keepdims=True)
                    if self.gamma.grad is None:
                        self.gamma.grad = grad_gamma.copy()
                    else:
                        self.gamma.grad += grad_gamma
                
                if self.beta.requires_grad:
                    grad_beta = np.sum(grad_output, 
                                      axis=tuple(range(len(x_data.shape) - normalized_ndim)),
                                      keepdims=True)
                    if self.beta.grad is None:
                        self.beta.grad = grad_beta.copy()
                    else:
                        self.beta.grad += grad_beta
                
                if x.requires_grad:
                    normalized_size = np.prod(self.normalized_shape)
                    batch_shape = x_data.shape[:-normalized_ndim] if normalized_ndim > 0 else ()
                    batch_size = np.prod(batch_shape) if batch_shape else 1
                    
                    grad_normalized = grad_output * gamma_data
                    
                    grad_var = np.sum(grad_normalized * (x_data - mean), 
                                     axis=normalized_dims, keepdims=True)
                    grad_var = grad_var * (-0.5) * np.power(var + eps, -1.5)
                    
                    grad_mean = np.sum(grad_normalized * (-1.0 / np.sqrt(var + eps)), 
                                      axis=normalized_dims, keepdims=True)
                    grad_mean = grad_mean + grad_var * np.sum(-2 * (x_data - mean), 
                                                               axis=normalized_dims, keepdims=True) / normalized_size
                    
                    grad_input = grad_normalized / np.sqrt(var + eps)
                    grad_input = grad_input + grad_var * 2 * (x_data - mean) / normalized_size
                    grad_input = grad_input + grad_mean / normalized_size
                    
                    if x.grad is None:
                        x.grad = grad_input.copy()
                    else:
                        x.grad += grad_input
            
            result._backward_fn = _backward
        
        return result
    
    def __repr__(self) -> str:
        return f"LayerNorm(normalized_shape={self.normalized_shape}, eps={self.eps})"
    
    def state_dict(self) -> Dict:
        state = super().state_dict()
        state.update({
            'normalized_shape': self.normalized_shape,
            'eps': self.eps
        })
        return state
    
    def load_state_dict(self, state_dict: Dict):
        super().load_state_dict(state_dict)
        if 'normalized_shape' in state_dict:
            self.normalized_shape = state_dict['normalized_shape']
        if 'eps' in state_dict:
            self.eps = state_dict['eps']
