"""
Backend system tests.

Tests the backend abstraction layer and NumPy backend implementation.
PyTorch and JAX backends are tested conditionally when available.
"""

from __future__ import annotations

from typing import Any

import pytest
import numpy as np

from mdg.backends import get_backend, BackendRegistry
from mdg.backends.numpy_backend import NumpyBackend


# =============================================================================
# Backend Registry Tests
# =============================================================================


class TestBackendRegistry:
    """Tests for BackendRegistry class."""

    def test_numpy_backend_registered(self) -> None:
        """NumPy backend should be registered by default."""
        backends = BackendRegistry.available()
        assert "numpy" in backends

    def test_get_numpy_backend(self) -> None:
        """Should get NumPy backend instance."""
        backend = get_backend("numpy")
        assert isinstance(backend, NumpyBackend)

    def test_get_default_backend(self) -> None:
        """Default backend should be NumPy."""
        backend = get_backend()
        assert isinstance(backend, NumpyBackend)

    def test_invalid_backend_raises_error(self) -> None:
        """Should raise error for unknown backend."""
        with pytest.raises(ValueError, match="not registered"):
            get_backend("unknown_backend")

    def test_get_available_backends(self) -> None:
        """Should return list of available backends."""
        backends = BackendRegistry.available()
        assert isinstance(backends, list)
        assert len(backends) >= 1


# =============================================================================
# NumPy Backend Tests
# =============================================================================


class TestNumpyBackendArrayCreation:
    """Tests for NumPy backend array creation methods."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend()

    def test_array_from_list(self, backend: NumpyBackend) -> None:
        """Should create array from list."""
        arr = backend.array([1.0, 2.0, 3.0])
        assert isinstance(arr, np.ndarray)
        np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0])

    def test_array_with_dtype(self, backend: NumpyBackend) -> None:
        """Should create array with specified dtype."""
        arr = backend.array([1, 2, 3], dtype="float32")
        assert arr.dtype == np.float32

    def test_zeros(self, backend: NumpyBackend) -> None:
        """Should create zeros array."""
        arr = backend.zeros((3, 4))
        assert arr.shape == (3, 4)
        assert np.all(arr == 0.0)

    def test_ones(self, backend: NumpyBackend) -> None:
        """Should create ones array."""
        arr = backend.ones((2, 3))
        assert arr.shape == (2, 3)
        assert np.all(arr == 1.0)

    def test_zeros_like(self, backend: NumpyBackend) -> None:
        """Should create zeros with same shape."""
        x = backend.array([[1, 2], [3, 4]])
        arr = backend.zeros_like(x)
        assert arr.shape == x.shape
        assert np.all(arr == 0.0)

    def test_ones_like(self, backend: NumpyBackend) -> None:
        """Should create ones with same shape."""
        x = backend.array([[1, 2], [3, 4]])
        arr = backend.ones_like(x)
        assert arr.shape == x.shape
        assert np.all(arr == 1.0)


class TestNumpyBackendMathOperations:
    """Tests for NumPy backend math operations."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend()

    def test_add(self, backend: NumpyBackend) -> None:
        """Should add arrays."""
        a = backend.array([1.0, 2.0])
        b = backend.array([3.0, 4.0])
        result = backend.add(a, b)
        np.testing.assert_array_equal(result, [4.0, 6.0])

    def test_subtract(self, backend: NumpyBackend) -> None:
        """Should subtract arrays."""
        a = backend.array([5.0, 7.0])
        b = backend.array([2.0, 3.0])
        result = backend.subtract(a, b)
        np.testing.assert_array_equal(result, [3.0, 4.0])

    def test_multiply(self, backend: NumpyBackend) -> None:
        """Should multiply arrays elementwise."""
        a = backend.array([2.0, 3.0])
        b = backend.array([4.0, 5.0])
        result = backend.multiply(a, b)
        np.testing.assert_array_equal(result, [8.0, 15.0])

    def test_divide(self, backend: NumpyBackend) -> None:
        """Should divide arrays elementwise."""
        a = backend.array([10.0, 15.0])
        b = backend.array([2.0, 3.0])
        result = backend.divide(a, b)
        np.testing.assert_array_equal(result, [5.0, 5.0])

    def test_dot(self, backend: NumpyBackend) -> None:
        """Should compute dot product."""
        a = backend.array([1.0, 2.0, 3.0])
        b = backend.array([4.0, 5.0, 6.0])
        result = backend.dot(a, b)
        assert result == 32.0

    def test_matmul(self, backend: NumpyBackend) -> None:
        """Should perform matrix multiplication."""
        a = backend.array([[1.0, 2.0], [3.0, 4.0]])
        b = backend.array([[5.0, 6.0], [7.0, 8.0]])
        result = backend.matmul(a, b)
        expected = np.array([[19.0, 22.0], [43.0, 50.0]])
        np.testing.assert_array_equal(result, expected)

    def test_exp(self, backend: NumpyBackend) -> None:
        """Should compute exponential."""
        x = backend.array([0.0, 1.0])
        result = backend.exp(x)
        np.testing.assert_array_almost_equal(result, [1.0, np.e])

    def test_log(self, backend: NumpyBackend) -> None:
        """Should compute natural logarithm."""
        x = backend.array([1.0, np.e])
        result = backend.log(x)
        np.testing.assert_array_almost_equal(result, [0.0, 1.0])

    def test_sqrt(self, backend: NumpyBackend) -> None:
        """Should compute square root."""
        x = backend.array([4.0, 9.0, 16.0])
        result = backend.sqrt(x)
        np.testing.assert_array_equal(result, [2.0, 3.0, 4.0])

    def test_abs(self, backend: NumpyBackend) -> None:
        """Should compute absolute value."""
        x = backend.array([-1.0, 2.0, -3.0])
        result = backend.abs(x)
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])

    def test_clip(self, backend: NumpyBackend) -> None:
        """Should clip values to range."""
        x = backend.array([0.5, 1.5, 2.5, 3.5])
        result = backend.clip(x, 1.0, 3.0)
        np.testing.assert_array_equal(result, [1.0, 1.5, 2.5, 3.0])


class TestNumpyBackendReductions:
    """Tests for NumPy backend reduction operations."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend()

    def test_sum_all(self, backend: NumpyBackend) -> None:
        """Should sum all elements."""
        x = backend.array([[1.0, 2.0], [3.0, 4.0]])
        result = backend.sum(x)
        assert result == 10.0

    def test_sum_axis(self, backend: NumpyBackend) -> None:
        """Should sum along axis."""
        x = backend.array([[1.0, 2.0], [3.0, 4.0]])
        result = backend.sum(x, axis=0)
        np.testing.assert_array_equal(result, [4.0, 6.0])

    def test_mean_all(self, backend: NumpyBackend) -> None:
        """Should compute mean of all elements."""
        x = backend.array([[1.0, 2.0], [3.0, 4.0]])
        result = backend.mean(x)
        assert result == 2.5

    def test_mean_axis(self, backend: NumpyBackend) -> None:
        """Should compute mean along axis."""
        x = backend.array([[1.0, 2.0], [3.0, 4.0]])
        result = backend.mean(x, axis=1)
        np.testing.assert_array_equal(result, [1.5, 3.5])

    def test_max(self, backend: NumpyBackend) -> None:
        """Should find maximum."""
        x = backend.array([1.0, 5.0, 3.0])
        result = backend.max(x)
        assert result == 5.0

    def test_min(self, backend: NumpyBackend) -> None:
        """Should find minimum."""
        x = backend.array([1.0, 5.0, 3.0])
        result = backend.min(x)
        assert result == 1.0

    def test_argmax(self, backend: NumpyBackend) -> None:
        """Should find index of maximum."""
        x = backend.array([1.0, 5.0, 3.0])
        result = backend.argmax(x)
        assert result == 1

    def test_argmin(self, backend: NumpyBackend) -> None:
        """Should find index of minimum."""
        x = backend.array([5.0, 1.0, 3.0])
        result = backend.argmin(x)
        assert result == 1


class TestNumpyBackendSpecialFunctions:
    """Tests for NumPy backend special functions."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend()

    def test_softmax(self, backend: NumpyBackend) -> None:
        """Should compute softmax probabilities."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.softmax(x)
        
        # Check properties of softmax
        assert np.all(result >= 0)  # Non-negative
        np.testing.assert_almost_equal(backend.sum(result), 1.0)  # Sums to 1
        assert result[2] > result[1] > result[0]  # Order preserved

    def test_sigmoid(self, backend: NumpyBackend) -> None:
        """Should compute sigmoid."""
        x = backend.array([0.0, -10.0, 10.0])
        result = backend.sigmoid(x)
        
        assert abs(result[0] - 0.5) < 1e-10
        assert result[1] < 0.01
        assert result[2] > 0.99

    def test_tanh(self, backend: NumpyBackend) -> None:
        """Should compute hyperbolic tangent."""
        x = backend.array([0.0, 1.0])
        result = backend.tanh(x)
        np.testing.assert_array_almost_equal(result, [0.0, np.tanh(1.0)])

    def test_relu(self, backend: NumpyBackend) -> None:
        """Should compute ReLU."""
        x = backend.array([-1.0, 0.0, 1.0, 2.0])
        result = backend.relu(x)
        np.testing.assert_array_equal(result, [0.0, 0.0, 1.0, 2.0])


class TestNumpyBackendRandom:
    """Tests for NumPy backend random operations."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend(seed=42)

    def test_random_uniform_range(self, backend: NumpyBackend) -> None:
        """Should generate uniform samples in range."""
        samples = backend.random_uniform((1000,), low=2.0, high=5.0)
        assert np.all(samples >= 2.0)
        assert np.all(samples <= 5.0)

    def test_random_uniform_shape(self, backend: NumpyBackend) -> None:
        """Should generate correct shape."""
        samples = backend.random_uniform((3, 4))
        assert samples.shape == (3, 4)

    def test_random_normal_stats(self, backend: NumpyBackend) -> None:
        """Should generate approximately normal samples."""
        samples = backend.random_normal((10000,), mean=5.0, std=2.0)
        assert abs(np.mean(samples) - 5.0) < 0.1
        assert abs(np.std(samples) - 2.0) < 0.1

    def test_random_choice_uniform(self, backend: NumpyBackend) -> None:
        """Should choose from options."""
        choices = [backend.random_choice(5) for _ in range(100)]
        assert all(0 <= c < 5 for c in choices)

    def test_random_choice_weighted(self, backend: NumpyBackend) -> None:
        """Should respect probabilities."""
        # Heavily weight first option
        probs = backend.array([0.9, 0.05, 0.05])
        choices = [int(backend.random_choice(3, p=probs)) for _ in range(100)]
        
        # First option should dominate
        count_zero = sum(1 for c in choices if c == 0)
        assert count_zero > 70

    def test_set_seed_reproducibility(self, backend: NumpyBackend) -> None:
        """Should produce same results with same seed."""
        backend.set_seed(123)
        samples1 = backend.random_uniform((5,))
        
        backend.set_seed(123)
        samples2 = backend.random_uniform((5,))
        
        np.testing.assert_array_equal(samples1, samples2)


class TestNumpyBackendConversion:
    """Tests for NumPy backend conversion methods."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend()

    def test_to_numpy(self, backend: NumpyBackend) -> None:
        """Should convert to numpy array."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.to_numpy(x)
        assert isinstance(result, np.ndarray)

    def test_to_scalar(self, backend: NumpyBackend) -> None:
        """Should extract scalar value."""
        x = backend.array([3.14])
        result = backend.to_scalar(x[0])
        assert isinstance(result, float)
        assert result == 3.14

    def test_to_list(self, backend: NumpyBackend) -> None:
        """Should convert to Python list."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.to_list(x)
        assert isinstance(result, list)
        assert result == [1.0, 2.0, 3.0]


class TestNumpyBackendShapeOperations:
    """Tests for NumPy backend shape operations."""

    @pytest.fixture
    def backend(self) -> NumpyBackend:
        return NumpyBackend()

    def test_reshape(self, backend: NumpyBackend) -> None:
        """Should reshape array."""
        x = backend.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        result = backend.reshape(x, (2, 3))
        assert result.shape == (2, 3)

    def test_squeeze(self, backend: NumpyBackend) -> None:
        """Should remove singleton dimensions."""
        x = backend.ones((1, 3, 1))
        result = backend.squeeze(x)
        assert result.shape == (3,)

    def test_squeeze_axis(self, backend: NumpyBackend) -> None:
        """Should remove specific singleton dimension."""
        x = backend.ones((1, 3, 1))
        result = backend.squeeze(x, axis=0)
        assert result.shape == (3, 1)

    def test_expand_dims(self, backend: NumpyBackend) -> None:
        """Should add dimension."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.expand_dims(x, axis=0)
        assert result.shape == (1, 3)

    def test_concatenate(self, backend: NumpyBackend) -> None:
        """Should concatenate arrays."""
        a = backend.array([1.0, 2.0])
        b = backend.array([3.0, 4.0])
        result = backend.concatenate([a, b])
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0, 4.0])

    def test_stack(self, backend: NumpyBackend) -> None:
        """Should stack arrays."""
        a = backend.array([1.0, 2.0])
        b = backend.array([3.0, 4.0])
        result = backend.stack([a, b])
        expected = np.array([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_array_equal(result, expected)


# =============================================================================
# Conditional PyTorch Backend Tests
# =============================================================================


try:
    from mdg.backends.torch_backend import TorchBackend, TORCH_AVAILABLE
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestTorchBackend:
    """Tests for PyTorch backend when available."""

    @pytest.fixture
    def backend(self) -> Any:
        return TorchBackend()  # type: ignore[possibly-undefined]

    def test_backend_registration(self) -> None:
        """PyTorch backend should be registered when available."""
        backends = BackendRegistry.available()
        assert "torch" in backends

    def test_array_creation(self, backend: Any) -> None:
        """Should create tensor from list."""
        import torch
        arr = backend.array([1.0, 2.0, 3.0])
        assert isinstance(arr, torch.Tensor)

    def test_softmax(self, backend: Any) -> None:
        """Should compute softmax."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.softmax(x)
        assert abs(backend.to_scalar(backend.sum(result)) - 1.0) < 1e-6

    def test_to_numpy_conversion(self, backend: Any) -> None:
        """Should convert to numpy."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.to_numpy(x)
        assert isinstance(result, np.ndarray)


# =============================================================================
# Conditional JAX Backend Tests
# =============================================================================


try:
    from mdg.backends.jax_backend import JAXBackend, JAX_AVAILABLE
except ImportError:
    JAX_AVAILABLE = False


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")
class TestJAXBackend:
    """Tests for JAX backend when available."""

    @pytest.fixture
    def backend(self) -> Any:
        return JAXBackend()  # type: ignore[possibly-undefined]

    def test_backend_registration(self) -> None:
        """JAX backend should be registered when available."""
        backends = BackendRegistry.available()
        assert "jax" in backends

    def test_array_creation(self, backend: Any) -> None:
        """Should create array from list."""
        arr = backend.array([1.0, 2.0, 3.0])
        # Check it's a JAX array
        assert hasattr(arr, 'shape')
        assert arr.shape == (3,)

    def test_softmax(self, backend: Any) -> None:
        """Should compute softmax."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.softmax(x)
        assert abs(backend.to_scalar(backend.sum(result)) - 1.0) < 1e-6

    def test_to_numpy_conversion(self, backend: Any) -> None:
        """Should convert to numpy."""
        x = backend.array([1.0, 2.0, 3.0])
        result = backend.to_numpy(x)
        assert isinstance(result, np.ndarray)
