from typing import Any, Dict, List, Optional, Tuple, Callable
from .tensor import Tensor
import numpy as np

class Module:
    def __init__(self):
        self.training: bool = True
        self._parameters: Dict[str, Tensor] = {}
        self._modules: Dict[str, 'Module'] = {}
        self._l2_regularization: float = 0.0
    
    def __setattr__(self, name: str, value: Any):
        if isinstance(value, Tensor) and value.is_parameter:
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        super().__setattr__(name, value)
    
    def __getattr__(self, name: str):
        if '_parameters' in self.__dict__ and name in self._parameters:
            return self._parameters[name]
        if '_modules' in self.__dict__ and name in self._modules:
            return self._modules[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
    
    def parameters(self) -> List[Tensor]:
        params = []
        for param in self._parameters.values():
            params.append(param)
        for module in self._modules.values():
            params.extend(module.parameters())
        return params
    
    def named_parameters(self) -> List[Tuple[str, Tensor]]:
        params = []
        for name, param in self._parameters.items():
            params.append((name, param))
        for module_name, module in self._modules.items():
            for name, param in module.named_parameters():
                params.append((f"{module_name}.{name}", param))
        return params
    
    def train(self, mode: bool = True):
        self.training = mode
        for module in self._modules.values():
            module.train(mode)
        return self
    
    def eval(self):
        return self.train(False)
    
    def l2_regularization_loss(self) -> float:
        loss = 0.0
        for param in self.parameters():
            if param.is_parameter:
                loss += np.sum(param.data ** 2)
        return self._l2_regularization * loss
    
    def set_l2_regularization(self, weight_decay: float):
        self._l2_regularization = weight_decay
    
    def zero_grad(self, set_to_none: bool = False):
        for param in self.parameters():
            if set_to_none:
                param.grad = None
            else:
                param.grad = None
    
    def forward(self, *inputs: Any) -> Any:
        raise NotImplementedError
    
    def __call__(self, *inputs: Any) -> Any:
        return self.forward(*inputs)
    
    def state_dict(self) -> Dict[str, Any]:
        state = {
            '_l2_regularization': self._l2_regularization,
            'parameters': {},
            'modules': {}
        }
        for name, param in self._parameters.items():
            state['parameters'][name] = param.data.copy()
        for name, module in self._modules.items():
            state['modules'][name] = module.state_dict()
        return state
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        if '_l2_regularization' in state_dict:
            self._l2_regularization = state_dict['_l2_regularization']
        
        if 'parameters' in state_dict:
            for name, data in state_dict['parameters'].items():
                if name in self._parameters:
                    self._parameters[name].data = data.copy()
        
        if 'modules' in state_dict:
            for name, module_state in state_dict['modules'].items():
                if name in self._modules:
                    self._modules[name].load_state_dict(module_state)


class Sequential(Module):
    def __init__(self, *modules: Module):
        super().__init__()
        self._layers: List[Module] = list(modules)
        for i, module in enumerate(modules):
            setattr(self, f"layer_{i}", module)
    
    def forward(self, x: Tensor) -> Tensor:
        for layer in self._layers:
            x = layer(x)
        return x
    
    def __getitem__(self, index: int) -> Module:
        return self._layers[index]
    
    def __len__(self) -> int:
        return len(self._layers)
    
    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state['_layers'] = [layer.state_dict() for layer in self._layers]
        return state
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        super().load_state_dict(state_dict)
        if '_layers' in state_dict:
            for i, layer_state in enumerate(state_dict['_layers']):
                if i < len(self._layers):
                    self._layers[i].load_state_dict(layer_state)
