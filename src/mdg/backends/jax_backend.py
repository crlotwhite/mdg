"""
JAX backend implementation.

This backend is optional and requires JAX to be installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mdg.backends.base import Backend

try:
    import jax
    import jax.numpy as jnp
    from jax import random as jax_random
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jax = None  # type: ignore
    jnp = None  # type: ignore
    jax_random = None  # type: ignore


class JAXBackend(Backend):
    """
    JAX backend implementation.
    
    Provides JAX arrays for array operations, enabling
    JIT compilation, automatic differentiation, and vectorization.
    
    Requires: jax>=0.4, jaxlib>=0.4
    
    Example:
        >>> backend = JAXBackend()
        >>> x = backend.array([1.0, 2.0, 3.0])
        >>> backend.softmax(x)
        Array([0.09, 0.24, 0.67], dtype=float32)
    """
    
    name: str = "jax"
    
    def __init__(self, seed: int = 0) -> None:
        """
        Initialize JAX backend.
        
        Args:
            seed: Random seed (JAX requires explicit key management)
        """
        if not JAX_AVAILABLE:
            raise ImportError(
                "JAX is not installed. Install with: pip install jax jaxlib"
            )
        
        self._key = jax_random.PRNGKey(seed)
    
    def _next_key(self) -> Any:
        """Get next random key and update internal state."""
        self._key, subkey = jax_random.split(self._key)
        return subkey
    
    def _get_dtype(self, dtype: str | None) -> Any:
        """Convert string dtype to jax dtype."""
        if dtype is None:
            return jnp.float64
        dtype_map = {
            "float32": jnp.float32,
            "float64": jnp.float64,
            "int32": jnp.int32,
            "int64": jnp.int64,
        }
        return dtype_map.get(dtype, jnp.float64)
    
    # =========================================================================
    # Array Creation
    # =========================================================================
    
    def array(
        self,
        data: Any,
        dtype: str | None = None,
    ) -> Any:
        jax_dtype = self._get_dtype(dtype)
        return jnp.asarray(data, dtype=jax_dtype)
    
    def zeros(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> Any:
        jax_dtype = self._get_dtype(dtype)
        return jnp.zeros(shape, dtype=jax_dtype)
    
    def ones(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> Any:
        jax_dtype = self._get_dtype(dtype)
        return jnp.ones(shape, dtype=jax_dtype)
    
    def zeros_like(self, x: Any) -> Any:
        return jnp.zeros_like(x)
    
    def ones_like(self, x: Any) -> Any:
        return jnp.ones_like(x)
    
    # =========================================================================
    # Mathematical Operations
    # =========================================================================
    
    def add(self, a: Any, b: Any) -> Any:
        return jnp.add(a, b)
    
    def subtract(self, a: Any, b: Any) -> Any:
        return jnp.subtract(a, b)
    
    def multiply(self, a: Any, b: Any) -> Any:
        return jnp.multiply(a, b)
    
    def divide(self, a: Any, b: Any) -> Any:
        return jnp.divide(a, b)
    
    def dot(self, a: Any, b: Any) -> Any:
        return jnp.dot(a, b)
    
    def matmul(self, a: Any, b: Any) -> Any:
        return jnp.matmul(a, b)
    
    def exp(self, x: Any) -> Any:
        return jnp.exp(x)
    
    def log(self, x: Any) -> Any:
        return jnp.log(x)
    
    def sqrt(self, x: Any) -> Any:
        return jnp.sqrt(x)
    
    def abs(self, x: Any) -> Any:
        return jnp.abs(x)
    
    def clip(self, x: Any, min_val: float, max_val: float) -> Any:
        return jnp.clip(x, min_val, max_val)
    
    # =========================================================================
    # Reduction Operations
    # =========================================================================
    
    def sum(self, x: Any, axis: int | None = None) -> Any:
        return jnp.sum(x, axis=axis)
    
    def mean(self, x: Any, axis: int | None = None) -> Any:
        return jnp.mean(x, axis=axis)
    
    def max(self, x: Any, axis: int | None = None) -> Any:
        return jnp.max(x, axis=axis)
    
    def min(self, x: Any, axis: int | None = None) -> Any:
        return jnp.min(x, axis=axis)
    
    def argmax(self, x: Any, axis: int | None = None) -> Any:
        return jnp.argmax(x, axis=axis)
    
    def argmin(self, x: Any, axis: int | None = None) -> Any:
        return jnp.argmin(x, axis=axis)
    
    # =========================================================================
    # Special Functions
    # =========================================================================
    
    def softmax(self, x: Any, axis: int = -1) -> Any:
        return jax.nn.softmax(x, axis=axis)
    
    def sigmoid(self, x: Any) -> Any:
        return jax.nn.sigmoid(x)
    
    def tanh(self, x: Any) -> Any:
        return jnp.tanh(x)
    
    def relu(self, x: Any) -> Any:
        return jax.nn.relu(x)
    
    # =========================================================================
    # Random Operations
    # =========================================================================
    
    def random_uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0.0,
        high: float = 1.0,
    ) -> Any:
        key = self._next_key()
        return jax_random.uniform(key, shape, minval=low, maxval=high)
    
    def random_normal(
        self,
        shape: tuple[int, ...],
        mean: float = 0.0,
        std: float = 1.0,
    ) -> Any:
        key = self._next_key()
        return jax_random.normal(key, shape) * std + mean
    
    def random_choice(
        self,
        n: int,
        p: Any | None = None,
        size: int = 1,
    ) -> Any:
        key = self._next_key()
        
        if p is None:
            indices = jax_random.randint(key, (size,), 0, n)
        else:
            if not isinstance(p, jnp.ndarray):
                p = jnp.asarray(p)
            indices = jax_random.choice(key, n, shape=(size,), p=p)
        
        if size == 1:
            return int(indices[0])
        return indices
    
    def set_seed(self, seed: int) -> None:
        self._key = jax_random.PRNGKey(seed)
    
    # =========================================================================
    # Conversion
    # =========================================================================
    
    def to_numpy(self, x: Any) -> NDArray[np.floating[Any]]:
        return np.asarray(x)
    
    def to_scalar(self, x: Any) -> float:
        return float(x)
    
    def to_list(self, x: Any) -> list[Any]:
        return np.asarray(x).tolist()
    
    # =========================================================================
    # Shape Operations
    # =========================================================================
    
    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any:
        return jnp.reshape(x, shape)
    
    def squeeze(self, x: Any, axis: int | None = None) -> Any:
        return jnp.squeeze(x, axis=axis)
    
    def expand_dims(self, x: Any, axis: int) -> Any:
        return jnp.expand_dims(x, axis=axis)
    
    def concatenate(self, arrays: list[Any], axis: int = 0) -> Any:
        return jnp.concatenate(arrays, axis=axis)
    
    def stack(self, arrays: list[Any], axis: int = 0) -> Any:
        return jnp.stack(arrays, axis=axis)
    
    # =========================================================================
    # JAX-Specific Methods
    # =========================================================================
    
    def jit(self, fn: Any) -> Any:
        """JIT compile a function."""
        return jax.jit(fn)
    
    def grad(self, fn: Any, argnums: int = 0) -> Any:
        """Get gradient function."""
        return jax.grad(fn, argnums=argnums)
    
    def value_and_grad(self, fn: Any, argnums: int = 0) -> Any:
        """Get function that returns both value and gradient."""
        return jax.value_and_grad(fn, argnums=argnums)
    
    def vmap(self, fn: Any, in_axes: int = 0) -> Any:
        """Vectorize a function."""
        return jax.vmap(fn, in_axes=in_axes)
