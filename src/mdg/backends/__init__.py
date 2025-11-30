"""
Backend abstraction for multi-framework support.

Provides a unified interface for array operations across
NumPy, PyTorch, and JAX backends.
"""

from mdg.backends.base import Backend, BackendRegistry, get_backend
from mdg.backends.numpy_backend import NumpyBackend

# Register NumPy backend by default
BackendRegistry.register("numpy", NumpyBackend)
BackendRegistry.set_default("numpy")

__all__ = [
    "Backend",
    "BackendRegistry",
    "get_backend",
    "NumpyBackend",
]

# Try to register optional backends
try:
    from mdg.backends.torch_backend import TorchBackend
    BackendRegistry.register("torch", TorchBackend)
    __all__.append("TorchBackend")
except ImportError:
    pass

try:
    from mdg.backends.jax_backend import JAXBackend
    BackendRegistry.register("jax", JAXBackend)
    __all__.append("JAXBackend")
except ImportError:
    pass
