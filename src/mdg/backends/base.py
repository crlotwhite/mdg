"""
Abstract backend interface and registry.

Defines the contract that all backends must implement and
provides a registry for managing available backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

# Type variable for array-like objects
ArrayType = TypeVar("ArrayType")


class Backend(ABC):
    """
    Abstract backend interface for array operations.
    
    All backends must implement these methods to ensure
    consistent behavior across NumPy, PyTorch, and JAX.
    
    Example:
        >>> backend = get_backend("numpy")
        >>> x = backend.array([1.0, 2.0, 3.0])
        >>> backend.softmax(x)
        array([0.09, 0.24, 0.67])
    """
    
    name: str = "abstract"
    
    # =========================================================================
    # Array Creation
    # =========================================================================
    
    @abstractmethod
    def array(
        self,
        data: Any,
        dtype: str | None = None,
    ) -> Any:
        """
        Create an array from data.
        
        Args:
            data: Input data (list, tuple, numpy array, etc.)
            dtype: Optional data type ("float32", "float64", etc.)
        
        Returns:
            Backend-specific array
        """
        pass
    
    @abstractmethod
    def zeros(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> Any:
        """Create zero-filled array."""
        pass
    
    @abstractmethod
    def ones(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> Any:
        """Create ones-filled array."""
        pass
    
    @abstractmethod
    def zeros_like(self, x: Any) -> Any:
        """Create zero-filled array with same shape as x."""
        pass
    
    @abstractmethod
    def ones_like(self, x: Any) -> Any:
        """Create ones-filled array with same shape as x."""
        pass
    
    # =========================================================================
    # Mathematical Operations
    # =========================================================================
    
    @abstractmethod
    def add(self, a: Any, b: Any) -> Any:
        """Element-wise addition."""
        pass
    
    @abstractmethod
    def subtract(self, a: Any, b: Any) -> Any:
        """Element-wise subtraction."""
        pass
    
    @abstractmethod
    def multiply(self, a: Any, b: Any) -> Any:
        """Element-wise multiplication."""
        pass
    
    @abstractmethod
    def divide(self, a: Any, b: Any) -> Any:
        """Element-wise division."""
        pass
    
    @abstractmethod
    def dot(self, a: Any, b: Any) -> Any:
        """Matrix/vector dot product."""
        pass
    
    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        """Matrix multiplication."""
        pass
    
    @abstractmethod
    def exp(self, x: Any) -> Any:
        """Element-wise exponential."""
        pass
    
    @abstractmethod
    def log(self, x: Any) -> Any:
        """Element-wise natural logarithm."""
        pass
    
    @abstractmethod
    def sqrt(self, x: Any) -> Any:
        """Element-wise square root."""
        pass
    
    @abstractmethod
    def abs(self, x: Any) -> Any:
        """Element-wise absolute value."""
        pass
    
    @abstractmethod
    def clip(self, x: Any, min_val: float, max_val: float) -> Any:
        """Clip values to range [min_val, max_val]."""
        pass
    
    # =========================================================================
    # Reduction Operations
    # =========================================================================
    
    @abstractmethod
    def sum(self, x: Any, axis: int | None = None) -> Any:
        """Sum over axis (or all elements if axis is None)."""
        pass
    
    @abstractmethod
    def mean(self, x: Any, axis: int | None = None) -> Any:
        """Mean over axis."""
        pass
    
    @abstractmethod
    def max(self, x: Any, axis: int | None = None) -> Any:
        """Maximum over axis."""
        pass
    
    @abstractmethod
    def min(self, x: Any, axis: int | None = None) -> Any:
        """Minimum over axis."""
        pass
    
    @abstractmethod
    def argmax(self, x: Any, axis: int | None = None) -> Any:
        """Index of maximum over axis."""
        pass
    
    @abstractmethod
    def argmin(self, x: Any, axis: int | None = None) -> Any:
        """Index of minimum over axis."""
        pass
    
    # =========================================================================
    # Special Functions
    # =========================================================================
    
    @abstractmethod
    def softmax(self, x: Any, axis: int = -1) -> Any:
        """
        Softmax function.
        
        Computes: exp(x) / sum(exp(x)) along axis.
        Uses numerical stability trick: subtract max before exp.
        """
        pass
    
    @abstractmethod
    def sigmoid(self, x: Any) -> Any:
        """Sigmoid function: 1 / (1 + exp(-x))."""
        pass
    
    @abstractmethod
    def tanh(self, x: Any) -> Any:
        """Hyperbolic tangent."""
        pass
    
    @abstractmethod
    def relu(self, x: Any) -> Any:
        """Rectified linear unit: max(0, x)."""
        pass
    
    # =========================================================================
    # Random Operations
    # =========================================================================
    
    @abstractmethod
    def random_uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0.0,
        high: float = 1.0,
    ) -> Any:
        """Generate uniform random values."""
        pass
    
    @abstractmethod
    def random_normal(
        self,
        shape: tuple[int, ...],
        mean: float = 0.0,
        std: float = 1.0,
    ) -> Any:
        """Generate normal random values."""
        pass
    
    @abstractmethod
    def random_choice(
        self,
        n: int,
        p: Any | None = None,
        size: int = 1,
    ) -> Any:
        """
        Random choice from range(n) with optional probabilities.
        
        Args:
            n: Upper bound (exclusive)
            p: Optional probability array of length n
            size: Number of samples to draw
        
        Returns:
            Sampled indices
        """
        pass
    
    @abstractmethod
    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        pass
    
    # =========================================================================
    # Conversion
    # =========================================================================
    
    @abstractmethod
    def to_numpy(self, x: Any) -> NDArray[np.floating[Any]]:
        """Convert to numpy array."""
        pass
    
    @abstractmethod
    def to_scalar(self, x: Any) -> float:
        """Convert single-element array to Python scalar."""
        pass
    
    @abstractmethod
    def to_list(self, x: Any) -> list[Any]:
        """Convert array to Python list."""
        pass
    
    # =========================================================================
    # Shape Operations
    # =========================================================================
    
    @abstractmethod
    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any:
        """Reshape array."""
        pass
    
    @abstractmethod
    def squeeze(self, x: Any, axis: int | None = None) -> Any:
        """Remove single-dimensional entries from shape."""
        pass
    
    @abstractmethod
    def expand_dims(self, x: Any, axis: int) -> Any:
        """Add a dimension at the specified axis."""
        pass
    
    @abstractmethod
    def concatenate(self, arrays: list[Any], axis: int = 0) -> Any:
        """Concatenate arrays along axis."""
        pass
    
    @abstractmethod
    def stack(self, arrays: list[Any], axis: int = 0) -> Any:
        """Stack arrays along new axis."""
        pass
    
    # =========================================================================
    # Utility Methods
    # =========================================================================
    
    def shape(self, x: Any) -> tuple[int, ...]:
        """Get shape of array."""
        return tuple(x.shape)
    
    def ndim(self, x: Any) -> int:
        """Get number of dimensions."""
        return len(x.shape)
    
    def size(self, x: Any) -> int:
        """Get total number of elements."""
        return int(np.prod(x.shape))


class BackendRegistry:
    """
    Registry for available backends.
    
    Manages backend registration and provides access to
    the current default backend.
    
    Example:
        >>> BackendRegistry.available()
        ['numpy', 'torch', 'jax']
        >>> BackendRegistry.set_default("torch")
        >>> backend = BackendRegistry.get()
    """
    
    _backends: dict[str, type[Backend]] = {}
    _instances: dict[str, Backend] = {}
    _default: str = "numpy"
    
    @classmethod
    def register(cls, name: str, backend_cls: type[Backend]) -> None:
        """
        Register a backend.
        
        Args:
            name: Backend name
            backend_cls: Backend class
        """
        cls._backends[name] = backend_cls
    
    @classmethod
    def get(cls, name: str | None = None) -> Backend:
        """
        Get a backend instance.
        
        Args:
            name: Backend name (uses default if None)
        
        Returns:
            Backend instance
        
        Raises:
            ValueError: If backend is not registered
        """
        name = name or cls._default
        
        if name not in cls._backends:
            available = ", ".join(cls._backends.keys())
            raise ValueError(
                f"Backend '{name}' not registered. Available: {available}"
            )
        
        # Lazy instantiation
        if name not in cls._instances:
            cls._instances[name] = cls._backends[name]()
        
        return cls._instances[name]
    
    @classmethod
    def set_default(cls, name: str) -> None:
        """
        Set the default backend.
        
        Args:
            name: Backend name
        
        Raises:
            ValueError: If backend is not registered
        """
        if name not in cls._backends:
            raise ValueError(f"Backend '{name}' not registered")
        cls._default = name
    
    @classmethod
    def get_default(cls) -> str:
        """Get the name of the default backend."""
        return cls._default
    
    @classmethod
    def available(cls) -> list[str]:
        """List available backend names."""
        return list(cls._backends.keys())
    
    @classmethod
    def is_available(cls, name: str) -> bool:
        """Check if a backend is available."""
        return name in cls._backends
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered backends and instances."""
        cls._backends.clear()
        cls._instances.clear()
        cls._default = "numpy"


def get_backend(name: str | None = None) -> Backend:
    """
    Get a backend instance.
    
    Convenience function for BackendRegistry.get().
    
    Args:
        name: Backend name (uses default if None)
    
    Returns:
        Backend instance
    
    Example:
        >>> backend = get_backend("numpy")
        >>> x = backend.array([1, 2, 3])
    """
    return BackendRegistry.get(name)
