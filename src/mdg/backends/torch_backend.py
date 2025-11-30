"""
PyTorch backend implementation.

This backend is optional and requires PyTorch to be installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mdg.backends.base import Backend

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore


class TorchBackend(Backend):
    """
    PyTorch backend implementation.
    
    Provides PyTorch tensors for array operations, enabling
    GPU acceleration and automatic differentiation.
    
    Requires: torch>=2.0
    
    Example:
        >>> backend = TorchBackend(device="cuda")
        >>> x = backend.array([1.0, 2.0, 3.0])
        >>> backend.softmax(x)
        tensor([0.0900, 0.2447, 0.6652], device='cuda:0')
    """
    
    name: str = "torch"
    
    def __init__(
        self,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        """
        Initialize PyTorch backend.
        
        Args:
            device: Device to use ("cpu", "cuda", "mps")
            seed: Optional random seed
        """
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is not installed. Install with: pip install torch"
            )
        
        self.device = torch.device(device)
        
        if seed is not None:
            self.set_seed(seed)
    
    def _get_dtype(self, dtype: str | None) -> "torch.dtype":
        """Convert string dtype to torch dtype."""
        if dtype is None:
            return torch.float64
        dtype_map = {
            "float32": torch.float32,
            "float64": torch.float64,
            "int32": torch.int32,
            "int64": torch.int64,
        }
        return dtype_map.get(dtype, torch.float64)
    
    # =========================================================================
    # Array Creation
    # =========================================================================
    
    def array(
        self,
        data: Any,
        dtype: str | None = None,
    ) -> "torch.Tensor":
        torch_dtype = self._get_dtype(dtype)
        if isinstance(data, torch.Tensor):
            return data.to(device=self.device, dtype=torch_dtype)
        return torch.tensor(data, dtype=torch_dtype, device=self.device)
    
    def zeros(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> "torch.Tensor":
        torch_dtype = self._get_dtype(dtype)
        return torch.zeros(shape, dtype=torch_dtype, device=self.device)
    
    def ones(
        self,
        shape: tuple[int, ...],
        dtype: str | None = None,
    ) -> "torch.Tensor":
        torch_dtype = self._get_dtype(dtype)
        return torch.ones(shape, dtype=torch_dtype, device=self.device)
    
    def zeros_like(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.zeros_like(x)
    
    def ones_like(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.ones_like(x)
    
    # =========================================================================
    # Mathematical Operations
    # =========================================================================
    
    def add(self, a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return torch.add(a, b)
    
    def subtract(self, a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return torch.subtract(a, b)
    
    def multiply(self, a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return torch.multiply(a, b)
    
    def divide(self, a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return torch.divide(a, b)
    
    def dot(self, a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return torch.dot(a.flatten(), b.flatten())
    
    def matmul(self, a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return torch.matmul(a, b)
    
    def exp(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.exp(x)
    
    def log(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.log(x)
    
    def sqrt(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.sqrt(x)
    
    def abs(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.abs(x)
    
    def clip(
        self,
        x: "torch.Tensor",
        min_val: float,
        max_val: float,
    ) -> "torch.Tensor":
        return torch.clamp(x, min_val, max_val)
    
    # =========================================================================
    # Reduction Operations
    # =========================================================================
    
    def sum(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.sum(x)
        return torch.sum(x, dim=axis)
    
    def mean(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.mean(x)
        return torch.mean(x, dim=axis)
    
    def max(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.max(x)
        return torch.max(x, dim=axis).values
    
    def min(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.min(x)
        return torch.min(x, dim=axis).values
    
    def argmax(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.argmax(x)
        return torch.argmax(x, dim=axis)
    
    def argmin(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.argmin(x)
        return torch.argmin(x, dim=axis)
    
    # =========================================================================
    # Special Functions
    # =========================================================================
    
    def softmax(self, x: "torch.Tensor", axis: int = -1) -> "torch.Tensor":
        return torch.softmax(x, dim=axis)
    
    def sigmoid(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.sigmoid(x)
    
    def tanh(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.tanh(x)
    
    def relu(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.relu(x)
    
    # =========================================================================
    # Random Operations
    # =========================================================================
    
    def random_uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0.0,
        high: float = 1.0,
    ) -> "torch.Tensor":
        return torch.rand(shape, device=self.device) * (high - low) + low
    
    def random_normal(
        self,
        shape: tuple[int, ...],
        mean: float = 0.0,
        std: float = 1.0,
    ) -> "torch.Tensor":
        return torch.randn(shape, device=self.device) * std + mean
    
    def random_choice(
        self,
        n: int,
        p: "torch.Tensor | None" = None,
        size: int = 1,
    ) -> Any:
        if p is None:
            indices = torch.randint(0, n, (size,), device=self.device)
        else:
            if not isinstance(p, torch.Tensor):
                p = self.array(p)
            indices = torch.multinomial(p, size, replacement=True)
        
        if size == 1:
            return indices.item()
        return indices
    
    def set_seed(self, seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    # =========================================================================
    # Conversion
    # =========================================================================
    
    def to_numpy(self, x: "torch.Tensor") -> NDArray[np.floating[Any]]:
        return x.detach().cpu().numpy()
    
    def to_scalar(self, x: "torch.Tensor") -> float:
        return x.item()
    
    def to_list(self, x: "torch.Tensor") -> list[Any]:
        return x.tolist()
    
    # =========================================================================
    # Shape Operations
    # =========================================================================
    
    def reshape(
        self,
        x: "torch.Tensor",
        shape: tuple[int, ...],
    ) -> "torch.Tensor":
        return torch.reshape(x, shape)
    
    def squeeze(
        self,
        x: "torch.Tensor",
        axis: int | None = None,
    ) -> "torch.Tensor":
        if axis is None:
            return torch.squeeze(x)
        return torch.squeeze(x, dim=axis)
    
    def expand_dims(self, x: "torch.Tensor", axis: int) -> "torch.Tensor":
        return torch.unsqueeze(x, dim=axis)
    
    def concatenate(
        self,
        arrays: list["torch.Tensor"],
        axis: int = 0,
    ) -> "torch.Tensor":
        return torch.cat(arrays, dim=axis)
    
    def stack(
        self,
        arrays: list["torch.Tensor"],
        axis: int = 0,
    ) -> "torch.Tensor":
        return torch.stack(arrays, dim=axis)
    
    # =========================================================================
    # PyTorch-Specific Methods
    # =========================================================================
    
    def requires_grad(self, x: "torch.Tensor", value: bool = True) -> "torch.Tensor":
        """Enable or disable gradient tracking."""
        return x.requires_grad_(value)
    
    def detach(self, x: "torch.Tensor") -> "torch.Tensor":
        """Detach from computation graph."""
        return x.detach()
    
    def backward(self, loss: "torch.Tensor") -> None:
        """Compute gradients."""
        loss.backward()
    
    def to_device(self, x: "torch.Tensor", device: str) -> "torch.Tensor":
        """Move tensor to device."""
        return x.to(device)
