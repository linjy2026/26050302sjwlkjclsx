from typing import List, Dict, Any
from .tensor import Tensor
from .module import Module
import numpy as np

class Optimizer:
    def __init__(self, params: List[Tensor], lr: float = 0.01):
        self.params = params
        self.lr = lr
        self._state: Dict[int, Any] = {}
    
    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.zero_grad()
    
    def step(self):
        raise NotImplementedError
    
    def state_dict(self) -> Dict[str, Any]:
        state = {
            'lr': self.lr,
            'state': {}
        }
        for i, param in enumerate(self.params):
            if id(param) in self._state:
                state['state'][i] = self._state[id(param)]
        return state
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        if 'lr' in state_dict:
            self.lr = state_dict['lr']
        if 'state' in state_dict:
            for i, param in enumerate(self.params):
                if i in state_dict['state']:
                    self._state[id(param)] = state_dict['state'][i]


class SGD(Optimizer):
    def __init__(self, params: List[Tensor], lr: float = 0.01, 
                 momentum: float = 0.0, weight_decay: float = 0.0,
                 nesterov: bool = False):
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
    
    def step(self):
        for param in self.params:
            if param.grad is None:
                continue
            
            grad = param.grad.copy()
            
            if self.weight_decay != 0:
                grad += self.weight_decay * param.data
            
            if self.momentum != 0:
                param_id = id(param)
                if param_id not in self._state:
                    self._state[param_id] = np.zeros_like(param.data)
                
                velocity = self._state[param_id]
                velocity = self.momentum * velocity - self.lr * grad
                self._state[param_id] = velocity
                
                if self.nesterov:
                    param.data += self.momentum * velocity - self.lr * grad
                else:
                    param.data += velocity
            else:
                param.data -= self.lr * grad
    
    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state.update({
            'momentum': self.momentum,
            'weight_decay': self.weight_decay,
            'nesterov': self.nesterov
        })
        return state
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        super().load_state_dict(state_dict)
        if 'momentum' in state_dict:
            self.momentum = state_dict['momentum']
        if 'weight_decay' in state_dict:
            self.weight_decay = state_dict['weight_decay']
        if 'nesterov' in state_dict:
            self.nesterov = state_dict['nesterov']
