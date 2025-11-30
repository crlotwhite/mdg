# Memorial Decision Graph (MDG)

> **⚠️ DISCLAIMER**: This library is for **EDUCATIONAL and RESEARCH purposes only**. 
> It must **NOT** be used for clinical diagnosis, treatment planning, or any medical decision-making.

A Python library for computational psychiatry research and education. MDG represents human thought and decision processes as directed graphs with psychiatric phenotype presets.

## Overview

The Memorial Decision Graph (MDG) provides a unifying data structure for modeling cognitive and decision-making processes, with particular application to computational psychiatry research.

### Key Features

- **ThoughtNode**: Represents conscious mental states with feature vectors
- **LatentNode (Ghost Node)**: Represents unconscious influences on decision-making
- **DecisionEdge**: Represents transitions between states with rewards/costs
- **Psychiatric Phenotypes**: Pre-configured parameter sets for ADHD, depression, anxiety
- **Multi-Backend Support**: NumPy (default), with optional PyTorch and JAX backends

## Installation

```bash
pip install mdg
```

For development:
```bash
pip install mdg[dev]
```

For all optional dependencies:
```bash
pip install mdg[all]
```

## Quick Start

```python
from mdg import MemorialDecisionGraph, ThoughtNode

# Create a decision graph
graph = MemorialDecisionGraph()

# Add mental states
start = graph.add_thought(features=[0.5, 0.3, 0.7])  # [valence, arousal, engagement]
option_a = graph.add_thought(features=[0.8, 0.2, 0.9])
option_b = graph.add_thought(features=[0.3, 0.6, 0.4])

# Add transitions with rewards and costs
graph.add_edge(start, option_a, reward=5.0, cost=2.0)
graph.add_edge(start, option_b, reward=2.0, cost=0.5)

# Compute transition probabilities
probs = graph.compute_transition_probs(start)
print(probs)  # {option_a.id: 0.73, option_b.id: 0.27}

# Simulate an episode
episode = graph.simulate_episode(start, max_steps=10)
print(f"Total reward: {episode.total_reward}")
```

## Psychiatric Phenotypes

MDG includes pre-configured parameter sets based on computational psychiatry research:

```python
from mdg.phenotypes import ADHDProfile, DepressionProfile, AnxietyProfile

# Get ADHD parameters
adhd = ADHDProfile()
params = adhd.get_transition_parameters()

print(params.reward_sensitivity)    # 1.2 (increased for salience)
print(params.discount_factor)       # 0.7 (more impulsive)
print(params.inverse_temperature)   # 2.5 (higher exploration)
```

### Parameter Mappings

| Condition | Reward Sensitivity | Temporal Discount | Exploration | Effort Sensitivity |
|-----------|-------------------|-------------------|-------------|-------------------|
| Typical   | 1.0               | 0.99              | 1.0 (β)     | 1.0               |
| ADHD      | 0.4–0.6           | 0.8–0.9           | 0.5–1.0     | 0.8               |
| Depression| 0.3–0.5           | 0.95              | 3.0–5.0     | 1.5–2.5           |
| Anxiety   | 0.9               | 0.95              | 2.5–4.0     | 1.0               |

## Documentation

See the [docs/](docs/) directory for:
- [THEORY.md](docs/THEORY.md) - Theoretical foundations
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - Library architecture

## Research and Educational Use

This library is designed to:

1. **Teach** computational psychiatry concepts through interactive examples
2. **Explore** hypotheses about cognitive mechanisms in psychiatric conditions
3. **Prototype** computational models for research

### What This Library is NOT

- ❌ A diagnostic tool
- ❌ A treatment recommendation system
- ❌ A replacement for clinical judgment
- ❌ Validated for any clinical application

The parameter values and phenotype mappings are simplified approximations based on research literature. They do not capture the full complexity of psychiatric conditions, which involve biological, psychological, social, and contextual factors.

## Contributing

Contributions are welcome! Please see our contributing guidelines.

## License

MIT License

## Citation

If you use MDG in your research, please cite:

```bibtex
@software{mdg2024,
  title = {Memorial Decision Graph: A Python Library for Computational Psychiatry},
  year = {2024},
  url = {https://github.com/mdg-project/mdg}
}
```

## References

1. Huys, Q. J. M., et al. (2016). Computational psychiatry as a bridge from neuroscience to clinical applications. *Nature Neuroscience*.
2. Adams, R. A., et al. (2016). Computational Psychiatry: towards a mathematically informed understanding of mental illness. *Journal of Neurology, Neurosurgery & Psychiatry*.
3. Mathys, C. et al. (2011). A Bayesian foundation for individual learning under uncertainty. *Frontiers in Human Neuroscience*.
