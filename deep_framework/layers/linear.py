from typing import Optional
import numpy as np
from ..core.tensor import Tensor
from ..core.module import Module


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        
        limit = np.sqrt(6 / (in_features + out_features))
        weight_data = np.random.uniform(-limit, limit, (in_features, out_features))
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
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}{bias_str})"
    
    def state_dict(self):
        state = super().state_dict()
        state.update({
            'in_features': self.in_features,
            'out_features': self.out_features,
            'use_bias': self.use_bias
        })
        return state
