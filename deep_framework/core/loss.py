from typing import Optional
from .tensor import Tensor
import numpy as np

class Loss:
    def __init__(self, reduction: str = 'mean'):
        self.reduction = reduction
    
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        raise NotImplementedError
    
    def __call__(self, input: Tensor, target: Tensor) -> Tensor:
        return self.forward(input, target)


class MSELoss(Loss):
    def __init__(self, reduction: str = 'mean'):
        super().__init__(reduction)
    
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if isinstance(target, np.ndarray):
            target = Tensor(target)
        
        diff = input - target
        squared = diff.pow(2)
        
        if self.reduction == 'mean':
            return squared.mean()
        elif self.reduction == 'sum':
            return squared.sum()
        else:
            return squared


class CrossEntropyLoss(Loss):
    def __init__(self, reduction: str = 'mean'):
        super().__init__(reduction)
    
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if isinstance(target, np.ndarray):
            target = Tensor(target)
        
        input_data = input.data
        target_data = target.data
        
        input_data = input_data - np.max(input_data, axis=-1, keepdims=True)
        exp_input = np.exp(input_data)
        sum_exp = np.sum(exp_input, axis=-1, keepdims=True)
        log_softmax = input_data - np.log(sum_exp + 1e-10)
        
        if target_data.ndim == 1 or target_data.shape[-1] != input_data.shape[-1]:
            batch_size = input_data.shape[0]
            num_classes = input_data.shape[-1]
            
            if target_data.ndim == 2 and target_data.shape[1] == 1:
                target_data = target_data.flatten()
            
            if np.issubdtype(target_data.dtype, np.floating):
                target_classes = target_data.astype(np.int64)
            else:
                target_classes = target_data.astype(np.int64)
            
            one_hot = np.zeros((batch_size, num_classes), dtype=np.float64)
            one_hot[np.arange(batch_size), target_classes] = 1.0
            target_data = one_hot
        
        loss = -np.sum(target_data * log_softmax, axis=-1)
        
        requires_grad = input.requires_grad
        if self.reduction == 'mean':
            result = Tensor(np.mean(loss), requires_grad=requires_grad)
        elif self.reduction == 'sum':
            result = Tensor(np.sum(loss), requires_grad=requires_grad)
        else:
            result = Tensor(loss, requires_grad=requires_grad)
        
        if requires_grad:
            result._prev_tensors = [input]
            def _backward():
                batch_size = input_data.shape[0]
                probs = np.exp(log_softmax)
                
                grad_input = probs - target_data
                
                if self.reduction == 'mean':
                    grad_input = grad_input / batch_size
                    grad_input = grad_input * result.grad
                elif self.reduction == 'sum':
                    grad_input = grad_input * result.grad
                else:
                    grad_input = grad_input * result.grad[..., np.newaxis]
                
                if input.grad is None:
                    input.grad = grad_input.copy()
                else:
                    input.grad += grad_input
            
            result._backward_fn = _backward
        
        return result


class BCELoss(Loss):
    def __init__(self, reduction: str = 'mean'):
        super().__init__(reduction)
    
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if isinstance(target, np.ndarray):
            target = Tensor(target)
        
        input_clamped = input.clip(1e-7, 1 - 1e-7)
        
        loss = -target * input_clamped.log() - (1 - target) * (1 - input_clamped).log()
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
