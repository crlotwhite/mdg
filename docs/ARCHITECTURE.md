# MDG Library Architecture

> **Version**: 0.1.0  
> **Status**: Design Document

---

## 1. Package Structure

```
mdg/
├── pyproject.toml              # Build configuration (Hatchling)
├── README.md                   # Project overview and quick start
├── LICENSE                     # MIT License
├── docs/
│   ├── THEORY.md              # Theoretical foundations
│   ├── ARCHITECTURE.md        # This document
│   └── api/                   # API documentation (Sphinx/mkdocs)
│
├── src/
│   └── mdg/
│       ├── __init__.py        # Package exports
│       ├── py.typed           # PEP 561 marker
│       │
│       ├── core/              # Core data structures
│       │   ├── __init__.py
│       │   ├── nodes.py       # ThoughtNode, LatentNode
│       │   ├── edges.py       # DecisionEdge
│       │   ├── graph.py       # MemorialDecisionGraph
│       │   ├── trajectory.py  # Trajectory, Episode
│       │   └── parameters.py  # Parameter containers
│       │
│       ├── backends/          # Multi-backend abstraction
│       │   ├── __init__.py
│       │   ├── base.py        # Abstract backend interface
│       │   ├── numpy_backend.py
│       │   ├── torch_backend.py
│       │   └── jax_backend.py
│       │
│       ├── phenotypes/        # Psychiatric phenotype presets
│       │   ├── __init__.py
│       │   ├── base.py        # BasePhenotype
│       │   ├── adhd.py        # ADHDProfile
│       │   ├── depression.py  # DepressionProfile
│       │   ├── anxiety.py     # AnxietyProfile
│       │   └── typical.py     # TypicalProfile (baseline)
│       │
│       ├── learning/          # Learning algorithms
│       │   ├── __init__.py
│       │   ├── q_learning.py  # Q-learning updates
│       │   ├── rescorla_wagner.py
│       │   └── updaters.py    # Parameter update strategies
│       │
│       ├── simulation/        # Simulation utilities
│       │   ├── __init__.py
│       │   ├── simulator.py   # Episode simulation
│       │   ├── tasks.py       # Pre-defined decision tasks
│       │   └── metrics.py     # Trajectory analysis metrics
│       │
│       ├── visualization/     # Visualization utilities
│       │   ├── __init__.py
│       │   └── plotting.py    # Graph and trajectory plots
│       │
│       └── utils/             # Utilities
│           ├── __init__.py
│           ├── types.py       # Type aliases
│           └── validation.py  # Input validation
│
├── tests/                     # Test suite
│   ├── __init__.py
│   ├── conftest.py           # Pytest fixtures
│   ├── test_nodes.py
│   ├── test_edges.py
│   ├── test_graph.py
│   ├── test_trajectory.py
│   ├── test_phenotypes.py
│   ├── test_learning.py
│   └── test_simulation.py
│
└── examples/                  # Example scripts and notebooks
    ├── 01_basic_graph.py
    ├── 02_bandit_task.py
    ├── 03_phenotype_comparison.py
    ├── 04_trajectory_analysis.py
    └── notebooks/
        └── tutorial.ipynb
```

---

## 2. Module Responsibilities

### 2.1 Core Module (`mdg.core`)

The foundational data structures for the MDG framework.

#### `nodes.py` - Node Classes

```python
# ThoughtNode: Conscious mental state
class ThoughtNode:
    """
    Represents a conscious mental state at a specific moment.
    
    Attributes:
        id: Unique identifier (auto-generated UUID or user-provided)
        timestamp: Optional time index
        features: Feature vector (numpy array or backend tensor)
        values: Q-values for outgoing edges (computed lazily)
        metadata: Arbitrary key-value metadata
    """
    
    id: str
    timestamp: float | None
    features: ArrayLike  # Shape: (n_features,)
    metadata: dict[str, Any]
    
    def __init__(
        self,
        features: ArrayLike,
        *,
        id: str | None = None,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...
    
    def distance(self, other: "ThoughtNode", metric: str = "euclidean") -> float:
        """Compute distance to another ThoughtNode."""
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThoughtNode":
        """Deserialize from dictionary."""


# LatentNode: Unconscious influence (Ghost Node)
class LatentNode:
    """
    Represents a latent factor influencing transitions.
    
    Attributes:
        id: Unique identifier
        latent_state: Latent state vector
        influence_type: Type of influence (InfluenceType enum)
        parameters: Influence parameters
    """
    
    id: str
    latent_state: ArrayLike  # Shape: (n_latent,)
    influence_type: InfluenceType
    parameters: LatentParameters
    
    def __init__(
        self,
        influence_type: InfluenceType,
        parameters: LatentParameters,
        *,
        id: str | None = None,
        latent_state: ArrayLike | None = None,
    ) -> None: ...
    
    def apply_influence(
        self, 
        value: float, 
        context: dict[str, Any] | None = None
    ) -> float:
        """Apply this latent influence to a value."""


class InfluenceType(Enum):
    """Enumeration of latent influence types."""
    REWARD_BIAS = "reward_bias"
    THREAT_PRIOR = "threat_prior"
    TEMPORAL_DISCOUNT = "temporal_discount"
    LEARNING_RATE = "learning_rate"
    EXPLORATION_BIAS = "exploration_bias"
    ATTENTION_WEIGHT = "attention_weight"
    EFFORT_SENSITIVITY = "effort_sensitivity"


@dataclass
class LatentParameters:
    """Container for latent influence parameters."""
    value: float
    bounds: tuple[float, float] = (-inf, inf)
    learnable: bool = False
```

#### `edges.py` - Edge Classes

```python
class DecisionEdge:
    """
    Represents a transition between nodes.
    
    Attributes:
        source_id: Source node ID
        target_id: Target node ID
        probability: Transition probability (or None if computed dynamically)
        reward: Immediate reward
        cost: Transition cost (effort, risk)
        uncertainty: Uncertainty level
        edge_type: Type of edge (EdgeType enum)
        metadata: Action name, description, etc.
    """
    
    source_id: str
    target_id: str
    probability: float | None
    reward: float
    cost: float
    uncertainty: float
    edge_type: EdgeType
    metadata: dict[str, Any]
    
    def __init__(
        self,
        source_id: str,
        target_id: str,
        *,
        reward: float = 0.0,
        cost: float = 0.0,
        uncertainty: float = 0.0,
        probability: float | None = None,
        edge_type: EdgeType = EdgeType.ACTION,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...
    
    @property
    def net_value(self) -> float:
        """Compute reward - cost."""
    
    def compute_q_value(
        self,
        target_value: float,
        params: "TransitionParameters",
    ) -> float:
        """Compute Q-value for this edge."""


class EdgeType(Enum):
    """Types of edges in the MDG."""
    ACTION = "action"          # Deliberate choice
    DRIFT = "drift"            # Spontaneous transition
    INFLUENCE = "influence"    # Latent → Thought modulation
    MODULATION = "modulation"  # Latent → Edge modulation
```

#### `graph.py` - Main Graph Class

```python
class MemorialDecisionGraph:
    """
    Main MDG data structure.
    
    Internally uses NetworkX DiGraph for storage (composition pattern).
    Provides high-level API for psychiatric/cognitive modeling.
    """
    
    def __init__(
        self,
        *,
        backend: str = "numpy",
        default_parameters: "GraphParameters | None" = None,
    ) -> None: ...
    
    # === Node Operations ===
    
    def add_thought(
        self,
        features: ArrayLike,
        **kwargs,
    ) -> ThoughtNode:
        """Add a ThoughtNode to the graph."""
    
    def add_latent(
        self,
        influence_type: InfluenceType,
        parameters: LatentParameters,
        **kwargs,
    ) -> LatentNode:
        """Add a LatentNode to the graph."""
    
    def get_node(self, node_id: str) -> ThoughtNode | LatentNode:
        """Retrieve a node by ID."""
    
    def get_thoughts(self) -> list[ThoughtNode]:
        """Get all ThoughtNodes."""
    
    def get_latents(self) -> list[LatentNode]:
        """Get all LatentNodes."""
    
    # === Edge Operations ===
    
    def add_edge(
        self,
        source: str | ThoughtNode,
        target: str | ThoughtNode,
        **kwargs,
    ) -> DecisionEdge:
        """Add a DecisionEdge between nodes."""
    
    def get_edge(self, source_id: str, target_id: str) -> DecisionEdge | None:
        """Get edge between two nodes."""
    
    def get_outgoing(self, node_id: str) -> list[DecisionEdge]:
        """Get all outgoing edges from a node."""
    
    def get_incoming(self, node_id: str) -> list[DecisionEdge]:
        """Get all incoming edges to a node."""
    
    # === Value Computation ===
    
    def compute_q_values(
        self,
        node: str | ThoughtNode,
        params: "TransitionParameters | None" = None,
    ) -> dict[str, float]:
        """Compute Q-values for all outgoing edges."""
    
    def compute_transition_probs(
        self,
        node: str | ThoughtNode,
        params: "TransitionParameters | None" = None,
    ) -> dict[str, float]:
        """Compute transition probabilities (softmax over Q-values)."""
    
    def get_value(self, node: str | ThoughtNode) -> float:
        """Get estimated value of a node (max Q or expected value)."""
    
    # === Simulation ===
    
    def sample_transition(
        self,
        node: str | ThoughtNode,
        params: "TransitionParameters | None" = None,
    ) -> tuple[ThoughtNode, DecisionEdge, float]:
        """Sample next state, returning (next_node, edge, reward)."""
    
    def simulate_episode(
        self,
        start: str | ThoughtNode,
        max_steps: int = 100,
        terminal_condition: Callable[[ThoughtNode], bool] | None = None,
    ) -> "Trajectory":
        """Simulate a full episode from start node."""
    
    # === Learning ===
    
    def update_from_transition(
        self,
        source: str | ThoughtNode,
        target: str | ThoughtNode,
        reward: float,
        updater: "ValueUpdater | None" = None,
    ) -> float:
        """Update values from observed transition. Returns prediction error."""
    
    def update_from_trajectory(
        self,
        trajectory: "Trajectory",
        updater: "ValueUpdater | None" = None,
    ) -> list[float]:
        """Update values from full trajectory. Returns prediction errors."""
    
    # === Analysis ===
    
    def to_adjacency_matrix(self, weight: str = "probability") -> ArrayLike:
        """Export as adjacency matrix."""
    
    def to_networkx(self) -> nx.DiGraph:
        """Export to NetworkX DiGraph."""
    
    def compute_metrics(self, trajectory: "Trajectory") -> dict[str, float]:
        """Compute memorial metrics for a trajectory."""
    
    # === Serialization ===
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize graph to dictionary."""
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemorialDecisionGraph":
        """Deserialize graph from dictionary."""
    
    def save(self, path: str | Path) -> None:
        """Save graph to file (JSON or pickle)."""
    
    @classmethod
    def load(cls, path: str | Path) -> "MemorialDecisionGraph":
        """Load graph from file."""
```

#### `trajectory.py` - Trajectory Classes

```python
@dataclass
class Step:
    """Single step in a trajectory."""
    node_id: str
    timestamp: float
    reward: float
    edge_id: tuple[str, str] | None  # (source, target)
    metadata: dict[str, Any] = field(default_factory=dict)


class Trajectory:
    """
    Ordered sequence of visited states.
    
    Represents a single episode or segment of experience.
    """
    
    steps: list[Step]
    
    def __init__(self, steps: list[Step] | None = None) -> None: ...
    
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[Step]: ...
    def __getitem__(self, idx: int) -> Step: ...
    
    def append(
        self,
        node_id: str,
        reward: float = 0.0,
        edge_id: tuple[str, str] | None = None,
        timestamp: float | None = None,
        **metadata,
    ) -> None:
        """Add a step to the trajectory."""
    
    @property
    def total_reward(self) -> float:
        """Sum of all rewards."""
    
    @property
    def node_sequence(self) -> list[str]:
        """List of visited node IDs."""
    
    @property
    def duration(self) -> float:
        """Time from first to last step."""
    
    def get_revisits(self) -> dict[str, int]:
        """Count of visits per node."""
    
    def detect_loops(self, min_length: int = 2) -> list[list[str]]:
        """Detect repeated subsequences (loops)."""
    
    def compute_diversity(self) -> float:
        """Entropy of node visit distribution."""
    
    def get_valence_trajectory(
        self,
        graph: MemorialDecisionGraph,
        feature_idx: int = 0,
    ) -> list[float]:
        """Extract feature values across trajectory."""


class Episode(Trajectory):
    """
    A complete episode with start and terminal states.
    """
    
    start_node_id: str
    terminal_node_id: str | None
    outcome: str | None  # "success", "failure", "timeout", etc.
    
    @property
    def is_complete(self) -> bool:
        """Whether episode reached a terminal state."""
```

#### `parameters.py` - Parameter Containers

```python
@dataclass
class TransitionParameters:
    """Parameters governing transition computation."""
    
    # Reward processing
    reward_sensitivity: float = 1.0      # ρ
    
    # Temporal discounting
    discount_factor: float = 0.99        # γ (exponential)
    hyperbolic_k: float = 0.0            # k (hyperbolic, 0 = disabled)
    
    # Exploration
    inverse_temperature: float = 1.0     # β
    
    # Cost processing
    effort_sensitivity: float = 1.0      # s
    uncertainty_aversion: float = 0.5    # λ
    
    # Threat/safety
    threat_prior: float = 0.2            # π_threat
    
    def with_updates(self, **kwargs) -> "TransitionParameters":
        """Return copy with updated values."""


@dataclass
class LearningParameters:
    """Parameters governing learning updates."""
    
    # Learning rates
    learning_rate_positive: float = 0.1  # α+
    learning_rate_negative: float = 0.1  # α-
    learning_rate_safety: float = 0.1    # α_safety
    
    # Eligibility traces
    eligibility_decay: float = 0.9       # λ (TD(λ))
    
    def with_updates(self, **kwargs) -> "LearningParameters":
        """Return copy with updated values."""


@dataclass
class GraphParameters:
    """Combined parameters for the graph."""
    
    transition: TransitionParameters = field(default_factory=TransitionParameters)
    learning: LearningParameters = field(default_factory=LearningParameters)
    
    @classmethod
    def from_phenotype(cls, phenotype: "BasePhenotype") -> "GraphParameters":
        """Create parameters from a phenotype preset."""
```

---

### 2.2 Backend Module (`mdg.backends`)

Abstraction layer for multi-backend support.

#### `base.py` - Abstract Interface

```python
class Backend(ABC):
    """Abstract backend interface."""
    
    name: str
    
    @abstractmethod
    def array(self, data: Any, dtype: str | None = None) -> Any:
        """Create array from data."""
    
    @abstractmethod
    def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> Any:
        """Create zero-filled array."""
    
    @abstractmethod
    def ones(self, shape: tuple[int, ...], dtype: str | None = None) -> Any:
        """Create ones-filled array."""
    
    @abstractmethod
    def dot(self, a: Any, b: Any) -> Any:
        """Matrix/vector dot product."""
    
    @abstractmethod
    def exp(self, x: Any) -> Any:
        """Element-wise exponential."""
    
    @abstractmethod
    def log(self, x: Any) -> Any:
        """Element-wise logarithm."""
    
    @abstractmethod
    def softmax(self, x: Any, axis: int = -1) -> Any:
        """Softmax function."""
    
    @abstractmethod
    def sum(self, x: Any, axis: int | None = None) -> Any:
        """Sum over axis."""
    
    @abstractmethod
    def max(self, x: Any, axis: int | None = None) -> Any:
        """Max over axis."""
    
    @abstractmethod
    def argmax(self, x: Any, axis: int | None = None) -> Any:
        """Argmax over axis."""
    
    @abstractmethod
    def random_choice(
        self, 
        n: int, 
        p: Any | None = None,
    ) -> int:
        """Random choice with optional probabilities."""
    
    @abstractmethod
    def to_numpy(self, x: Any) -> np.ndarray:
        """Convert to numpy array."""


class BackendRegistry:
    """Registry for available backends."""
    
    _backends: dict[str, type[Backend]] = {}
    _current: Backend | None = None
    
    @classmethod
    def register(cls, name: str, backend_cls: type[Backend]) -> None:
        """Register a backend."""
    
    @classmethod
    def get(cls, name: str | None = None) -> Backend:
        """Get backend by name (or current default)."""
    
    @classmethod
    def set_default(cls, name: str) -> None:
        """Set the default backend."""
    
    @classmethod
    def available(cls) -> list[str]:
        """List available backends."""


# Convenience function
def get_backend(name: str | None = None) -> Backend:
    """Get the current or specified backend."""
    return BackendRegistry.get(name)
```

#### `numpy_backend.py` - NumPy Implementation

```python
class NumpyBackend(Backend):
    """NumPy backend implementation."""
    
    name = "numpy"
    
    def array(self, data, dtype=None):
        return np.asarray(data, dtype=dtype)
    
    def zeros(self, shape, dtype=None):
        return np.zeros(shape, dtype=dtype)
    
    # ... (all methods implemented with numpy)
```

#### `torch_backend.py` - PyTorch Implementation (Skeleton)

```python
class TorchBackend(Backend):
    """PyTorch backend implementation."""
    
    name = "torch"
    
    def __init__(self, device: str = "cpu"):
        self.device = device
    
    def array(self, data, dtype=None):
        import torch
        return torch.tensor(data, dtype=dtype, device=self.device)
    
    # ... (all methods implemented with torch)
    
    # Additional PyTorch-specific methods
    def to_tensor(self, x: Any, requires_grad: bool = False) -> "torch.Tensor":
        """Convert to PyTorch tensor with gradient tracking."""
    
    def backward(self, loss: "torch.Tensor") -> None:
        """Compute gradients."""
```

---

### 2.3 Phenotypes Module (`mdg.phenotypes`)

Psychiatric phenotype presets.

#### `base.py` - Base Phenotype

```python
class BasePhenotype(ABC):
    """
    Abstract base class for psychiatric phenotypes.
    
    Phenotypes define parameter presets that characterize
    computational patterns associated with psychiatric conditions.
    
    ⚠️ DISCLAIMER: These are simplified research models and must NOT
    be used for clinical diagnosis or treatment planning.
    """
    
    name: str
    description: str
    references: list[str]
    
    @abstractmethod
    def get_transition_parameters(self) -> TransitionParameters:
        """Get transition parameters for this phenotype."""
    
    @abstractmethod
    def get_learning_parameters(self) -> LearningParameters:
        """Get learning parameters for this phenotype."""
    
    def get_graph_parameters(self) -> GraphParameters:
        """Get combined graph parameters."""
        return GraphParameters(
            transition=self.get_transition_parameters(),
            learning=self.get_learning_parameters(),
        )
    
    def apply_to_graph(self, graph: MemorialDecisionGraph) -> None:
        """Apply this phenotype's parameters to a graph."""
    
    def describe(self) -> str:
        """Return human-readable description of the phenotype."""
```

#### `adhd.py` - ADHD Profile

```python
class ADHDProfile(BasePhenotype):
    """
    ADHD computational phenotype.
    
    Characterized by:
    - Reduced reward sensitivity (ρ ≈ 0.4-0.6)
    - Steep temporal discounting (k ≈ 0.08-0.15)
    - Low inverse temperature / high exploration (β ≈ 0.5-1.0)
    - Reduced positive learning rate (α+ ≈ 0.15-0.25)
    - Elevated negative learning rate (α- ≈ 0.4-0.5)
    
    ⚠️ FOR RESEARCH/EDUCATION ONLY - NOT FOR CLINICAL USE
    
    References:
    - Hierarchical RL models of ADHD (Nature, 2023)
    - Temporal discounting in ADHD populations
    """
    
    name = "ADHD"
    description = "Attention-Deficit/Hyperactivity Disorder computational profile"
    
    # Severity levels
    class Severity(Enum):
        MILD = "mild"
        MODERATE = "moderate"
        SEVERE = "severe"
    
    def __init__(self, severity: Severity = Severity.MODERATE):
        self.severity = severity
    
    def get_transition_parameters(self) -> TransitionParameters: ...
    def get_learning_parameters(self) -> LearningParameters: ...
```

#### `depression.py` - Depression Profile

```python
class DepressionProfile(BasePhenotype):
    """
    Major Depression computational phenotype.
    
    Characterized by:
    - Reduced reward sensitivity (ρ ≈ 0.3-0.5) - anhedonia
    - Elevated effort sensitivity (s ≈ 1.5-2.5)
    - Reduced positive learning rate (α+ ≈ 0.1-0.2)
    - High inverse temperature (β ≈ 3.0-5.0) - reduced exploration
    
    ⚠️ FOR RESEARCH/EDUCATION ONLY - NOT FOR CLINICAL USE
    """
    
    name = "Depression"
    # ...
```

#### `anxiety.py` - Anxiety Profile

```python
class AnxietyProfile(BasePhenotype):
    """
    Generalized Anxiety Disorder computational phenotype.
    
    Characterized by:
    - Elevated threat prior (π_threat ≈ 0.5-0.8)
    - Reduced safety learning rate (α_safety ≈ 0.15-0.25)
    - High uncertainty aversion (λ ≈ 1.5-2.5)
    - High inverse temperature (β ≈ 3.0-4.0) - reduced exploration
    
    ⚠️ FOR RESEARCH/EDUCATION ONLY - NOT FOR CLINICAL USE
    """
    
    name = "Anxiety"
    # ...
```

---

### 2.4 Learning Module (`mdg.learning`)

#### `q_learning.py` - Q-Learning Updates

```python
class QLearningUpdater:
    """
    Q-learning value updater with asymmetric learning rates.
    """
    
    def __init__(
        self,
        learning_rate_positive: float = 0.1,
        learning_rate_negative: float = 0.1,
        discount_factor: float = 0.99,
    ) -> None: ...
    
    def compute_prediction_error(
        self,
        reward: float,
        current_q: float,
        next_max_q: float,
    ) -> float:
        """Compute TD prediction error: δ = r + γ·max(Q') - Q"""
    
    def update(
        self,
        current_q: float,
        prediction_error: float,
    ) -> float:
        """Apply update: Q ← Q + α·δ"""
    
    def update_from_transition(
        self,
        graph: MemorialDecisionGraph,
        source_id: str,
        target_id: str,
        reward: float,
    ) -> float:
        """Update graph from observed transition."""
```

#### `rescorla_wagner.py` - Rescorla-Wagner Updates

```python
class RescorlaWagnerUpdater:
    """
    Rescorla-Wagner associative learning updater.
    """
    
    def __init__(
        self,
        learning_rate: float = 0.1,
        max_association: float = 1.0,
    ) -> None: ...
    
    def update(
        self,
        current_value: float,
        outcome: float,
    ) -> tuple[float, float]:
        """Update and return (new_value, prediction_error)."""
```

---

### 2.5 Simulation Module (`mdg.simulation`)

#### `simulator.py` - Episode Simulation

```python
class Simulator:
    """
    Episode simulation engine.
    """
    
    def __init__(
        self,
        graph: MemorialDecisionGraph,
        params: GraphParameters | None = None,
        seed: int | None = None,
    ) -> None: ...
    
    def run_episode(
        self,
        start_node: str | ThoughtNode,
        max_steps: int = 100,
        terminal_nodes: set[str] | None = None,
        terminal_condition: Callable[[ThoughtNode], bool] | None = None,
    ) -> Episode:
        """Run a single episode."""
    
    def run_episodes(
        self,
        start_node: str | ThoughtNode,
        n_episodes: int,
        **kwargs,
    ) -> list[Episode]:
        """Run multiple episodes."""
    
    def compare_phenotypes(
        self,
        phenotypes: list[BasePhenotype],
        start_node: str | ThoughtNode,
        n_episodes: int = 100,
        **kwargs,
    ) -> dict[str, list[Episode]]:
        """Run episodes for multiple phenotypes and compare."""
```

#### `tasks.py` - Pre-defined Decision Tasks

```python
def create_two_armed_bandit(
    reward_probs: tuple[float, float] = (0.7, 0.3),
    reward_magnitudes: tuple[float, float] = (1.0, 1.0),
) -> MemorialDecisionGraph:
    """Create a simple two-armed bandit task."""


def create_delay_discounting_task(
    immediate_reward: float = 5.0,
    delayed_reward: float = 10.0,
    delay_steps: int = 5,
) -> MemorialDecisionGraph:
    """Create a delay discounting task."""


def create_approach_avoidance_task(
    reward_magnitude: float = 10.0,
    threat_probability: float = 0.3,
    threat_magnitude: float = -20.0,
) -> MemorialDecisionGraph:
    """Create an approach-avoidance conflict task."""


def create_effort_task(
    low_effort_reward: float = 2.0,
    high_effort_reward: float = 10.0,
    effort_cost: float = 5.0,
) -> MemorialDecisionGraph:
    """Create an effort-based decision task."""
```

#### `metrics.py` - Trajectory Analysis

```python
def compute_revisitation_rate(trajectory: Trajectory) -> float:
    """Fraction of steps that revisit a previous node."""


def compute_loop_frequency(
    trajectory: Trajectory,
    min_loop_length: int = 2,
) -> float:
    """Frequency of detected loops."""


def compute_diversity_entropy(trajectory: Trajectory) -> float:
    """Shannon entropy of node visit distribution."""


def compute_reward_rate(trajectory: Trajectory) -> float:
    """Average reward per step."""


def compute_all_metrics(
    trajectory: Trajectory,
    graph: MemorialDecisionGraph | None = None,
) -> dict[str, float]:
    """Compute all available metrics."""
```

---

## 3. Public API Summary

### Top-Level Exports (`mdg/__init__.py`)

```python
# Core classes
from mdg.core.nodes import ThoughtNode, LatentNode, InfluenceType
from mdg.core.edges import DecisionEdge, EdgeType
from mdg.core.graph import MemorialDecisionGraph
from mdg.core.trajectory import Trajectory, Episode, Step
from mdg.core.parameters import (
    TransitionParameters,
    LearningParameters,
    GraphParameters,
)

# Phenotypes
from mdg.phenotypes import (
    BasePhenotype,
    TypicalProfile,
    ADHDProfile,
    DepressionProfile,
    AnxietyProfile,
)

# Learning
from mdg.learning import QLearningUpdater, RescorlaWagnerUpdater

# Simulation
from mdg.simulation import Simulator
from mdg.simulation.tasks import (
    create_two_armed_bandit,
    create_delay_discounting_task,
    create_approach_avoidance_task,
    create_effort_task,
)
from mdg.simulation.metrics import compute_all_metrics

# Backends
from mdg.backends import get_backend, BackendRegistry

# Version
__version__ = "0.1.0"
```

---

## 4. Dependencies

### Required (Core)

```toml
[project]
dependencies = [
    "numpy>=1.21.0",
    "networkx>=3.0",
]
```

### Optional (Backends & Visualization)

```toml
[project.optional-dependencies]
torch = ["torch>=2.0"]
jax = ["jax>=0.4", "jaxlib>=0.4"]
viz = ["matplotlib>=3.5", "seaborn>=0.12"]
all = ["mdg[torch,jax,viz]"]

dev = [
    "pytest>=7.0",
    "pytest-cov>=4.0",
    "mypy>=1.0",
    "ruff>=0.1",
]

docs = [
    "sphinx>=6.0",
    "sphinx-rtd-theme>=1.0",
    "myst-parser>=2.0",
]
```

---

## 5. Design Decisions

### 5.1 Composition over Inheritance

The `MemorialDecisionGraph` uses NetworkX `DiGraph` internally via composition, not inheritance. This provides:
- Flexibility to change internal representation
- Clean public API without NetworkX implementation details leaking
- Ability to add MDG-specific caching and optimization

### 5.2 Lazy Computation

Transition probabilities and Q-values are computed on-demand, not stored. This:
- Avoids stale values when parameters change
- Reduces memory for large graphs
- Simplifies update logic

### 5.3 Immutable Feature Vectors

`ThoughtNode.features` is immutable after creation. State changes create new nodes. This:
- Simplifies reasoning about graph state
- Enables safe trajectory storage
- Prevents subtle bugs from in-place modification

### 5.4 Parameter Composition

Parameters are organized hierarchically:
- `TransitionParameters`: How transitions are computed
- `LearningParameters`: How values are updated
- `GraphParameters`: Combined container

This allows:
- Fine-grained control
- Easy phenotype definitions
- Parameter sweeps for research

---

*Document Version: 0.1.0*  
*Last Updated: 2025-11-30*
