from typing import Optional, Union
import numpy as np
from ..core.tensor import Tensor
from ..core.module import Module


class Initializer:
    @staticmethod
    def xavier_uniform(shape: tuple, gain: float = 1.0) -> np.ndarray:
        fan_in = shape[0] if len(shape) >= 2 else shape[0]
        fan_out = shape[1] if len(shape) >= 2 else 1
        limit = gain * np.sqrt(6.0 / (fan_in + fan_out))
        return np.random.uniform(-limit, limit, shape)
    
    @staticmethod
    def xavier_normal(shape: tuple, gain: float = 1.0) -> np.ndarray:
        fan_in = shape[0] if len(shape) >= 2 else shape[0]
        fan_out = shape[1] if len(shape) >= 2 else 1
        std = gain * np.sqrt(2.0 / (fan_in + fan_out))
        return np.random.randn(*shape) * std
    
    @staticmethod
    def kaiming_uniform(shape: tuple, gain: float = 1.0, mode: str = 'fan_in') -> np.ndarray:
        fan = shape[0] if mode == 'fan_in' else (shape[1] if len(shape) >= 2 else 1)
        limit = gain * np.sqrt(3.0 / fan)
        return np.random.uniform(-limit, limit, shape)
    
    @staticmethod
    def kaiming_normal(shape: tuple, gain: float = 1.0, mode: str = 'fan_in') -> np.ndarray:
        fan = shape[0] if mode == 'fan_in' else (shape[1] if len(shape) >= 2 else 1)
        std = gain * np.sqrt(1.0 / fan)
        return np.random.randn(*shape) * std
    
    @staticmethod
    def zeros(shape: tuple) -> np.ndarray:
        return np.zeros(shape, dtype=np.float64)
    
    @staticmethod
    def ones(shape: tuple) -> np.ndarray:
        return np.ones(shape, dtype=np.float64)


def _get_gain(nonlinearity: str, param: Optional[float] = None) -> float:
    linear_fns = ['linear', 'conv1d', 'conv2d', 'conv3d', 'conv_transpose1d', 'conv_transpose2d', 'conv_transpose3d']
    if nonlinearity in linear_fns or nonlinearity == 'sigmoid':
        return 1.0
    elif nonlinearity == 'tanh':
        return 5.0 / 3.0
    elif nonlinearity == 'relu':
        return np.sqrt(2.0)
    elif nonlinearity == 'leaky_relu':
        if param is None:
            negative_slope = 0.01
        elif not isinstance(param, bool) and isinstance(param, int) or isinstance(param, float):
            negative_slope = param
        else:
            raise ValueError("negative_slope {} not a valid number".format(param))
        return np.sqrt(2.0 / (1 + negative_slope ** 2))
    else:
        raise ValueError("Unsupported nonlinearity {}".format(nonlinearity))


class Linear(Module):
    def __init__(self, 
                 in_features: int, 
                 out_features: int, 
                 bias: bool = True,
                 initialization: str = 'xavier_uniform',
                 gain: Optional[float] = None,
                 nonlinearity: Optional[str] = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.initialization = initialization
        
        if gain is None and nonlinearity is not None:
            gain = _get_gain(nonlinearity)
        elif gain is None:
            gain = 1.0
        
        self.gain = gain
        self.nonlinearity = nonlinearity
        
        weight_shape = (in_features, out_features)
        
        if initialization == 'xavier_uniform':
            weight_data = Initializer.xavier_uniform(weight_shape, gain)
        elif initialization == 'xavier_normal':
            weight_data = Initializer.xavier_normal(weight_shape, gain)
        elif initialization == 'kaiming_uniform':
            mode = 'fan_in' if nonlinearity in ['relu', 'leaky_relu'] else 'fan_in'
            weight_data = Initializer.kaiming_uniform(weight_shape, gain, mode)
        elif initialization == 'kaiming_normal':
            mode = 'fan_in' if nonlinearity in ['relu', 'leaky_relu'] else 'fan_in'
            weight_data = Initializer.kaiming_normal(weight_shape, gain, mode)
        else:
            limit = np.sqrt(6 / (in_features + out_features))
            weight_data = np.random.uniform(-limit, limit, weight_shape)
        
        self.weight = Tensor(weight_data, requires_grad=True, is_parameter=True)
        
        if bias:
            bias_data = np.zeros((1, out_features), dtype=np.float64)
            self.bias = Tensor(bias_data, requires_grad=True, is_parameter=True)
        else:
            self.bias = None
    
    def forward(self, x: Tensor) -> Tensor:
        output = x @ self.weight
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    def __repr__(self) -> str:
        bias_str = f", bias={self.use_bias}" if not self.use_bias else ""
        init_str = f", init={self.initialization}"
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}{bias_str}{init_str})"
    
    def state_dict(self):
        state = super().state_dict()
        state.update({
            'in_features': self.in_features,
            'out_features': self.out_features,
            'use_bias': self.use_bias,
            'initialization': self.initialization,
            'gain': self.gain,
            'nonlinearity': self.nonlinearity
        })
        return state
