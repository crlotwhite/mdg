# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-11-30

### Added

- **Core Data Structures**
  - `ThoughtNode`: Conscious mental states with feature vectors and metadata
  - `LatentNode`: Unconscious influences (ghost nodes) with influence types
  - `DecisionEdge`: Transitions with rewards, costs, and uncertainty
  - `MemorialDecisionGraph`: Main graph container with NetworkX backend

- **Transition Mechanics**
  - Softmax action selection with configurable inverse temperature (β)
  - Hyperbolic and exponential temporal discounting
  - Effort sensitivity and uncertainty aversion parameters

- **Learning Mechanisms**
  - Q-learning with asymmetric learning rates (α+/α-)
  - Eligibility traces for temporal credit assignment
  - Safety learning parameters for threat extinction

- **Psychiatric Phenotype Presets**
  - `ADHDProfile`: Steep discounting, asymmetric reward learning
  - `DepressionProfile`: Anhedonia, pessimistic learning bias
  - `AnxietyProfile`: Threat sensitivity, risk aversion

- **Multi-Backend Support**
  - NumPy backend (default)
  - PyTorch backend (optional, with GPU and gradient support)
  - JAX backend (optional, with JIT and vmap support)

- **Trajectory Analysis**
  - Revisitation rate computation
  - Loop detection
  - Diversity (entropy) metrics
  - Feature timeseries extraction

- **Serialization**
  - JSON and pickle export/import
  - NetworkX graph export

- **Documentation**
  - Comprehensive THEORY.md with mathematical foundations
  - ARCHITECTURE.md with design decisions
  - 4 example scripts demonstrating core features

### Notes

- This is an initial release for research and educational purposes
- NOT intended for clinical use
