from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..core.tensor import Tensor


class Dataset:
    def __init__(self):
        pass
    
    def __len__(self) -> int:
        raise NotImplementedError
    
    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, data: Union[np.ndarray, Tensor], 
                 targets: Union[np.ndarray, Tensor]):
        super().__init__()
        
        if isinstance(data, Tensor):
            self.data = data.data.copy()
        else:
            self.data = np.array(data, dtype=np.float64)
        
        if isinstance(targets, Tensor):
            self.targets = targets.data.copy()
        else:
            self.targets = np.array(targets, dtype=np.float64)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.data[index], self.targets[index]


class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: int = 1, 
                 shuffle: bool = False, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._indices = np.arange(len(dataset))
        self._current = 0
    
    def __len__(self) -> int:
        total = len(self.dataset)
        if self.drop_last:
            return total // self.batch_size
        else:
            return (total + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        self._current = 0
        if self.shuffle:
            np.random.shuffle(self._indices)
        return self
    
    def __next__(self) -> Tuple[Tensor, Tensor]:
        if self._current >= len(self.dataset):
            raise StopIteration
        
        start = self._current
        end = min(start + self.batch_size, len(self.dataset))
        
        if self.drop_last and (end - start) < self.batch_size:
            raise StopIteration
        
        batch_indices = self._indices[start:end]
        
        batch_data = []
        batch_targets = []
        
        for idx in batch_indices:
            data, target = self.dataset[idx]
            batch_data.append(data)
            batch_targets.append(target)
        
        batch_data = np.stack(batch_data, axis=0)
        batch_targets = np.stack(batch_targets, axis=0)
        
        self._current = end
        
        return Tensor(batch_data), Tensor(batch_targets)
    
    def get_all_data(self) -> Tuple[Tensor, Tensor]:
        all_data = []
        all_targets = []
        
        for i in range(len(self.dataset)):
            data, target = self.dataset[i]
            all_data.append(data)
            all_targets.append(target)
        
        all_data = np.stack(all_data, axis=0)
        all_targets = np.stack(all_targets, axis=0)
        
        return Tensor(all_data), Tensor(all_targets)
