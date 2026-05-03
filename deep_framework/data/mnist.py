import os
import gzip
import struct
import urllib.request
import numpy as np
from typing import Tuple, Optional

MNIST_URL = "http://yann.lecun.com/exdb/mnist/"
TRAIN_IMAGES = "train-images-idx3-ubyte.gz"
TRAIN_LABELS = "train-labels-idx1-ubyte.gz"
TEST_IMAGES = "t10k-images-idx3-ubyte.gz"
TEST_LABELS = "t10k-labels-idx1-ubyte.gz"

FILES = [TRAIN_IMAGES, TRAIN_LABELS, TEST_IMAGES, TEST_LABELS]


def download_mnist(data_dir: str = "./data"):
    os.makedirs(data_dir, exist_ok=True)
    
    for filename in FILES:
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            print(f"File {filename} already exists, skipping download.")
            continue
        
        url = MNIST_URL + filename
        print(f"Downloading {filename} from {url}...")
        
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"Downloaded {filename} successfully.")
        except Exception as e:
            print(f"Failed to download {filename}: {e}")
            raise


def load_idx3_ubyte(filepath: str) -> np.ndarray:
    with gzip.open(filepath, 'rb') as f:
        magic, num_items, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, f"Invalid magic number for images: {magic}"
        
        data = f.read(num_items * rows * cols)
        images = np.frombuffer(data, dtype=np.uint8)
        images = images.reshape(num_items, rows * cols)
        return images.astype(np.float64)


def load_idx1_ubyte(filepath: str) -> np.ndarray:
    with gzip.open(filepath, 'rb') as f:
        magic, num_items = struct.unpack('>II', f.read(8))
        assert magic == 2049, f"Invalid magic number for labels: {magic}"
        
        data = f.read(num_items)
        labels = np.frombuffer(data, dtype=np.uint8)
        return labels.astype(np.float64)


def load_mnist(data_dir: str = "./data", 
               normalize: bool = True,
               flatten: bool = True,
               download_if_missing: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if download_if_missing:
        for filename in FILES:
            filepath = os.path.join(data_dir, filename)
            if not os.path.exists(filepath):
                print(f"Missing {filename}, starting download...")
                download_mnist(data_dir)
                break
    
    train_images = load_idx3_ubyte(os.path.join(data_dir, TRAIN_IMAGES))
    train_labels = load_idx1_ubyte(os.path.join(data_dir, TRAIN_LABELS))
    test_images = load_idx3_ubyte(os.path.join(data_dir, TEST_IMAGES))
    test_labels = load_idx1_ubyte(os.path.join(data_dir, TEST_LABELS))
    
    if normalize:
        train_images = train_images / 255.0
        test_images = test_images / 255.0
    
    if not flatten:
        train_images = train_images.reshape(-1, 28, 28, 1)
        test_images = test_images.reshape(-1, 28, 28, 1)
    
    return train_images, train_labels, test_images, test_labels


def load_mnist_tensors(data_dir: str = "./data",
                        normalize: bool = True,
                        flatten: bool = True,
                        download_if_missing: bool = True,
                        one_hot: bool = False,
                        num_classes: int = 10):
    from ..core.tensor import Tensor
    
    train_images, train_labels, test_images, test_labels = load_mnist(
        data_dir, normalize, flatten, download_if_missing
    )
    
    if one_hot:
        train_labels = to_one_hot(train_labels, num_classes)
        test_labels = to_one_hot(test_labels, num_classes)
    
    return (
        Tensor(train_images),
        Tensor(train_labels),
        Tensor(test_images),
        Tensor(test_labels)
    )


def to_one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    batch_size = labels.shape[0]
    one_hot = np.zeros((batch_size, num_classes), dtype=np.float64)
    
    labels_int = labels.astype(np.int64)
    if labels_int.ndim > 1:
        labels_int = labels_int.flatten()
    
    one_hot[np.arange(batch_size), labels_int] = 1.0
    return one_hot
