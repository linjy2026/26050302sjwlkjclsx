from typing import List, Dict, Any, Optional, Callable
from .tensor import Tensor
from .module import Module
import numpy as np


def clip_grad_norm_(params: List[Tensor], max_norm: float, norm_type: float = 2.0) -> float:
    if max_norm <= 0:
        raise ValueError(f"max_norm should be positive, got {max_norm}")
    
    if len(params) == 0:
        return 0.0
    
    total_norm = 0.0
    for param in params:
        if param.grad is None:
            continue
        grad = param.grad
        if norm_type == float('inf'):
            param_norm = np.max(np.abs(grad))
        else:
            param_norm = np.power(np.sum(np.power(np.abs(grad), norm_type)), 1.0 / norm_type)
        if norm_type == float('inf'):
            total_norm = max(total_norm, param_norm)
        else:
            total_norm = total_norm + np.power(param_norm, norm_type)
    
    if norm_type != float('inf'):
        total_norm = np.power(total_norm, 1.0 / norm_type)
    
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for param in params:
            if param.grad is None:
                continue
            param.grad = param.grad * clip_coef
    
    return total_norm


def clip_grad_value_(params: List[Tensor], clip_value: float):
    if clip_value <= 0:
        raise ValueError(f"clip_value should be positive, got {clip_value}")
    
    for param in params:
        if param.grad is None:
            continue
        param.grad = np.clip(param.grad, -clip_value, clip_value)


class Optimizer:
    def __init__(self, params: List[Tensor], lr: float = 0.01):
        self.params = params
        self.lr = lr
        self._state: Dict[int, Any] = {}
        self._hooks: List[Callable] = []
    
    def zero_grad(self, set_to_none: bool = False):
        for param in self.params:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.zero_grad()
    
    def step(self):
        raise NotImplementedError
    
    def clip_grad_norm(self, max_norm: float, norm_type: float = 2.0) -> float:
        return clip_grad_norm_(self.params, max_norm, norm_type)
    
    def clip_grad_value(self, clip_value: float):
        clip_grad_value_(self.params, clip_value)
    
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
                 nesterov: bool = False, dampening: float = 0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.dampening = dampening
    
    def step(self):
        for param in self.params:
            if param.grad is None:
                continue
            
            grad = param.grad.copy()
            
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
            
            if self.momentum != 0:
                param_id = id(param)
                if param_id not in self._state:
                    self._state[param_id] = np.zeros_like(param.data)
                    buf = np.zeros_like(param.data)
                else:
                    buf = self._state[param_id]
                
                buf = self.momentum * buf + (1 - self.dampening) * grad
                self._state[param_id] = buf
                
                if self.nesterov:
                    grad = grad + self.momentum * buf
                else:
                    grad = buf
            
            param.data = param.data - self.lr * grad
    
    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state.update({
            'momentum': self.momentum,
            'weight_decay': self.weight_decay,
            'nesterov': self.nesterov,
            'dampening': self.dampening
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
        if 'dampening' in state_dict:
            self.dampening = state_dict['dampening']


class _LRScheduler:
    def __init__(self, optimizer: Optimizer, last_epoch: int = -1):
        self.optimizer = optimizer
        self.last_epoch = last_epoch
        self.base_lrs = [optimizer.lr]
        
        if last_epoch == -1:
            for group in self.optimizer.__dict__.get('param_groups', [[]]):
                self.base_lrs.append(self.optimizer.lr)
        else:
            self.step()
    
    def get_lr(self) -> float:
        raise NotImplementedError
    
    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = epoch
        
        values = self.get_lr()
        if isinstance(values, (list, tuple)):
            self.optimizer.lr = values[0] if values else self.optimizer.lr
        else:
            self.optimizer.lr = values


class StepLR(_LRScheduler):
    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1):
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self) -> float:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return self.base_lrs[0] * factor
    
    def state_dict(self) -> Dict[str, Any]:
        return {
            'step_size': self.step_size,
            'gamma': self.gamma,
            'last_epoch': self.last_epoch,
            'base_lrs': self.base_lrs
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.step_size = state_dict.get('step_size', 1)
        self.gamma = state_dict.get('gamma', 0.1)
        self.last_epoch = state_dict.get('last_epoch', -1)
        self.base_lrs = state_dict.get('base_lrs', [self.optimizer.lr])


class ExponentialLR(_LRScheduler):
    def __init__(self, optimizer: Optimizer, gamma: float = 0.1, last_epoch: int = -1):
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self) -> float:
        return self.base_lrs[0] * (self.gamma ** self.last_epoch)
    
    def state_dict(self) -> Dict[str, Any]:
        return {
            'gamma': self.gamma,
            'last_epoch': self.last_epoch,
            'base_lrs': self.base_lrs
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.gamma = state_dict.get('gamma', 0.1)
        self.last_epoch = state_dict.get('last_epoch', -1)
        self.base_lrs = state_dict.get('base_lrs', [self.optimizer.lr])


class ReduceLROnPlateau:
    def __init__(self, 
                 optimizer: Optimizer, 
                 mode: str = 'min',
                 factor: float = 0.1,
                 patience: int = 10,
                 threshold: float = 1e-4,
                 threshold_mode: str = 'rel',
                 cooldown: int = 0,
                 min_lr: float = 0.0,
                 eps: float = 1e-8):
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.threshold_mode = threshold_mode
        self.cooldown = cooldown
        self.min_lr = min_lr
        self.eps = eps
        
        self.cooldown_counter = 0
        self.patience_counter = 0
        self.best: Optional[float] = None
        self.last_epoch = 0
        self._init_is_better(mode, threshold_mode)
    
    def _init_is_better(self, mode: str, threshold_mode: str):
        if mode == 'min':
            self.mode_worse = float('inf')
        else:
            self.mode_worse = -float('inf')
        
        self.best = self.mode_worse
        
        if mode == 'min':
            if threshold_mode == 'rel':
                self.is_better = lambda a, best: a < best * (1 - self.threshold)
            else:
                self.is_better = lambda a, best: a < best - self.threshold
        else:
            if threshold_mode == 'rel':
                self.is_better = lambda a, best: a > best * (1 + self.threshold)
            else:
                self.is_better = lambda a, best: a > best + self.threshold
    
    def step(self, metrics: float):
        self.last_epoch += 1
        
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.patience_counter = 0
        
        current = float(metrics)
        
        if self.best is None or self.is_better(current, self.best):
            self.best = current
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        if self.patience_counter >= self.patience:
            old_lr = self.optimizer.lr
            if old_lr > self.min_lr + self.eps:
                new_lr = max(old_lr * self.factor, self.min_lr)
                self.optimizer.lr = new_lr
                print(f"Learning rate reduced from {old_lr} to {new_lr}")
                self.patience_counter = 0
                self.cooldown_counter = self.cooldown
        
        return None
    
    def state_dict(self) -> Dict[str, Any]:
        return {
            'mode': self.mode,
            'factor': self.factor,
            'patience': self.patience,
            'threshold': self.threshold,
            'threshold_mode': self.threshold_mode,
            'cooldown': self.cooldown,
            'min_lr': self.min_lr,
            'eps': self.eps,
            'cooldown_counter': self.cooldown_counter,
            'patience_counter': self.patience_counter,
            'best': self.best,
            'last_epoch': self.last_epoch
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.mode = state_dict.get('mode', 'min')
        self.factor = state_dict.get('factor', 0.1)
        self.patience = state_dict.get('patience', 10)
        self.threshold = state_dict.get('threshold', 1e-4)
        self.threshold_mode = state_dict.get('threshold_mode', 'rel')
        self.cooldown = state_dict.get('cooldown', 0)
        self.min_lr = state_dict.get('min_lr', 0.0)
        self.eps = state_dict.get('eps', 1e-8)
        self.cooldown_counter = state_dict.get('cooldown_counter', 0)
        self.patience_counter = state_dict.get('patience_counter', 0)
        self.best = state_dict.get('best', None)
        self.last_epoch = state_dict.get('last_epoch', 0)
        self._init_is_better(self.mode, self.threshold_mode)


class Adam(Optimizer):
    def __init__(self, params: List[Tensor], lr: float = 0.001,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
    
    def step(self):
        for param in self.params:
            if param.grad is None:
                continue
            
            grad = param.grad.copy()
            
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
            
            param_id = id(param)
            if param_id not in self._state:
                self._state[param_id] = {
                    'step': 0,
                    'exp_avg': np.zeros_like(param.data),
                    'exp_avg_sq': np.zeros_like(param.data)
                }
            
            state = self._state[param_id]
            state['step'] += 1
            
            exp_avg = state['exp_avg']
            exp_avg_sq = state['exp_avg_sq']
            
            exp_avg = self.beta1 * exp_avg + (1 - self.beta1) * grad
            exp_avg_sq = self.beta2 * exp_avg_sq + (1 - self.beta2) * (grad ** 2)
            
            bias_correction1 = 1 - (self.beta1 ** state['step'])
            bias_correction2 = 1 - (self.beta2 ** state['step'])
            
            step_size = self.lr * np.sqrt(bias_correction2) / bias_correction1
            
            denom = np.sqrt(exp_avg_sq) + self.eps
            param.data = param.data - step_size * (exp_avg / denom)
            
            state['exp_avg'] = exp_avg
            state['exp_avg_sq'] = exp_avg_sq
    
    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state.update({
            'beta1': self.beta1,
            'beta2': self.beta2,
            'eps': self.eps,
            'weight_decay': self.weight_decay
        })
        return state
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        super().load_state_dict(state_dict)
        self.beta1 = state_dict.get('beta1', 0.9)
        self.beta2 = state_dict.get('beta2', 0.999)
        self.eps = state_dict.get('eps', 1e-8)
        self.weight_decay = state_dict.get('weight_decay', 0.0)
