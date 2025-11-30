"""
NumPy backend implementation.

This is the default backend and is always available.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mdg.backends.base import Backend


class NumpyBackend(Backend):
    """
    NumPy backend implementation.
    
    The default backend using NumPy for all array operations.
    This backend is always available and serves as the reference
    implementation.
    """
    
    name: str = "numpy"
    
    def __init__(self, seed: int | None = None) -> None:
        """
        Initialize NumPy backend.
        
        Args:
            seed: Optional random seed
        """
        self._rng = np.random.default_rng(seed)
    
    # =========================================================================
    # Array Creation
    # =========================================================================
    
    def array(
        self,
        data: Any,
        dtype: str | None = None,
    ) -> NDArray[np.floating[Any]]:
        np_dtype = getattr(np, dtype) if dtype else np.float64
        return np.asarray(data, dtype=np_dtype)
    
    def zeros(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> NDArray[np.floating[Any]]:
        np_dtype = getattr(np, dtype) if dtype else np.float64
        return np.zeros(shape, dtype=np_dtype)
    
    def ones(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> NDArray[np.floating[Any]]:
        np_dtype = getattr(np, dtype) if dtype else np.float64
        return np.ones(shape, dtype=np_dtype)
    
    def zeros_like(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.zeros_like(x)
    
    def ones_like(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.ones_like(x)
    
    # =========================================================================
    # Mathematical Operations
    # =========================================================================
    
    def add(self, a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.add(a, b)
    
    def subtract(self, a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.subtract(a, b)
    
    def multiply(self, a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.multiply(a, b)
    
    def divide(self, a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.divide(a, b)
    
    def dot(self, a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.dot(a, b)
    
    def matmul(self, a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.matmul(a, b)
    
    def exp(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.exp(x)
    
    def log(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.log(x)
    
    def sqrt(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.sqrt(x)
    
    def abs(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.abs(x)
    
    def clip(
        self,
        x: NDArray[Any],
        min_val: float,
        max_val: float,
    ) -> NDArray[Any]:
        return np.clip(x, min_val, max_val)
    
    # =========================================================================
    # Reduction Operations
    # =========================================================================
    
    def sum(self, x: NDArray[Any], axis: int | None = None) -> NDArray[Any]:
        return np.sum(x, axis=axis)
    
    def mean(self, x: NDArray[Any], axis: int | None = None) -> NDArray[Any]:
        return np.mean(x, axis=axis)
    
    def max(self, x: NDArray[Any], axis: int | None = None) -> NDArray[Any]:
        return np.max(x, axis=axis)
    
    def min(self, x: NDArray[Any], axis: int | None = None) -> NDArray[Any]:
        return np.min(x, axis=axis)
    
    def argmax(self, x: NDArray[Any], axis: int | None = None) -> NDArray[Any]:
        return np.argmax(x, axis=axis)
    
    def argmin(self, x: NDArray[Any], axis: int | None = None) -> NDArray[Any]:
        return np.argmin(x, axis=axis)
    
    # =========================================================================
    # Special Functions
    # =========================================================================
    
    def softmax(self, x: NDArray[Any], axis: int = -1) -> NDArray[Any]:
        # Numerical stability: subtract max
        x_max = np.max(x, axis=axis, keepdims=True)
        exp_x = np.exp(x - x_max)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    def sigmoid(self, x: NDArray[Any]) -> NDArray[Any]:
        return 1.0 / (1.0 + np.exp(-x))
    
    def tanh(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.tanh(x)
    
    def relu(self, x: NDArray[Any]) -> NDArray[Any]:
        return np.maximum(0, x)
    
    # =========================================================================
    # Random Operations
    # =========================================================================
    
    def random_uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0.0,
        high: float = 1.0,
    ) -> NDArray[Any]:
        return self._rng.uniform(low, high, shape)
    
    def random_normal(
        self,
        shape: tuple[int, ...],
        mean: float = 0.0,
        std: float = 1.0,
    ) -> NDArray[Any]:
        return self._rng.normal(mean, std, shape)
    
    def random_choice(
        self,
        n: int,
        p: NDArray[Any] | None = None,
        size: int = 1,
    ) -> NDArray[np.intp]:
        result = self._rng.choice(n, size=size, p=p)
        if size == 1:
            return result.item()
        return result
    
    def set_seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
    
    # =========================================================================
    # Conversion
    # =========================================================================
    
    def to_numpy(self, x: NDArray[Any]) -> NDArray[np.floating[Any]]:
        return np.asarray(x)
    
    def to_scalar(self, x: NDArray[Any]) -> float:
        return float(x.item()) if hasattr(x, 'item') else float(x)
    
    def to_list(self, x: NDArray[Any]) -> list[Any]:
        return x.tolist()
    
    # =========================================================================
    # Shape Operations
    # =========================================================================
    
    def reshape(
        self,
        x: NDArray[Any],
        shape: tuple[int, ...],
    ) -> NDArray[Any]:
        return np.reshape(x, shape)
    
    def squeeze(
        self,
        x: NDArray[Any],
        axis: int | None = None,
    ) -> NDArray[Any]:
        return np.squeeze(x, axis=axis)
    
    def expand_dims(self, x: NDArray[Any], axis: int) -> NDArray[Any]:
        return np.expand_dims(x, axis=axis)
    
    def concatenate(
        self,
        arrays: list[NDArray[Any]],
        axis: int = 0,
    ) -> NDArray[Any]:
        return np.concatenate(arrays, axis=axis)
    
    def stack(
        self,
        arrays: list[NDArray[Any]],
        axis: int = 0,
    ) -> NDArray[Any]:
        return np.stack(arrays, axis=axis)
