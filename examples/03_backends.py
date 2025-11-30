"""
MDG Example: Multi-Backend Support

Demonstrates using different computational backends (NumPy, PyTorch, JAX).

Run:
    uv run python examples/03_backends.py
"""

from mdg import get_backend, BackendRegistry
import numpy as np


def demonstrate_backend(name: str) -> None:
    """Demonstrate a specific backend."""
    print(f"\n{'='*50}")
    print(f"Backend: {name}")
    print(f"{'='*50}")
    
    try:
        backend = get_backend(name)
        print(f"✓ Successfully loaded {name} backend")
    except (ValueError, ImportError) as e:
        print(f"✗ Backend not available: {e}")
        return
    
    # Basic array operations
    x = backend.array([1.0, 2.0, 3.0, 4.0])
    print(f"\nArray: {backend.to_list(x)}")
    
    # Softmax (core operation for decision-making)
    probs = backend.softmax(x)
    print(f"Softmax: {[f'{p:.3f}' for p in backend.to_list(probs)]}")
    
    # Sum and mean
    print(f"Sum: {backend.to_scalar(backend.sum(x)):.2f}")
    print(f"Mean: {backend.to_scalar(backend.mean(x)):.2f}")
    
    # Random operations (for sampling transitions)
    backend.set_seed(42)
    uniform = backend.random_uniform((3,))
    print(f"Random uniform: {[f'{u:.3f}' for u in backend.to_list(uniform)]}")
    
    # Weighted choice (for transition sampling)
    probs_np = np.array([0.1, 0.3, 0.6])
    choices = [backend.random_choice(3, p=backend.array(probs_np)) for _ in range(10)]
    print(f"Random choices (p=[0.1,0.3,0.6]): {choices}")
    
    # Backend-specific features
    if name == "torch":
        print("\nPyTorch-specific features:")
        print("  - GPU acceleration available")
        print("  - Automatic differentiation")
        
    elif name == "jax":
        print("\nJAX-specific features:")
        print("  - JIT compilation")
        print("  - Vectorization (vmap)")
        print("  - Automatic differentiation")


def main() -> None:
    """Demonstrate multi-backend support."""
    print("=" * 60)
    print("MDG Example: Multi-Backend Support")
    print("=" * 60)
    
    # List available backends
    available = BackendRegistry.available()
    print(f"\nAvailable backends: {available}")
    print(f"Default backend: {BackendRegistry.get_default()}")
    
    # Demonstrate each available backend
    for name in ["numpy", "torch", "jax"]:
        demonstrate_backend(name)
    
    # Performance comparison (simple benchmark)
    print("\n" + "=" * 60)
    print("Simple Performance Comparison")
    print("=" * 60)
    
    import time
    
    n_iterations = 1000
    array_size = 1000
    
    for name in available:
        try:
            backend = get_backend(name)
            
            # Create test data
            x = backend.random_uniform((array_size,))
            
            # Time softmax operations
            start = time.perf_counter()
            for _ in range(n_iterations):
                _ = backend.softmax(x)
            elapsed = time.perf_counter() - start
            
            print(f"\n{name}:")
            print(f"  {n_iterations} softmax operations on {array_size} elements")
            print(f"  Total time: {elapsed*1000:.2f} ms")
            print(f"  Per operation: {elapsed/n_iterations*1000:.4f} ms")
            
        except Exception as e:
            print(f"\n{name}: Error - {e}")
    
    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
