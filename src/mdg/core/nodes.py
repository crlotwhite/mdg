"""
Node classes for the Memorial Decision Graph.

This module defines:
- ThoughtNode: Conscious mental states
- LatentNode: Unconscious influences (Ghost Nodes)
- InfluenceType: Types of latent influences
- LatentParameters: Parameters for latent influences
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class InfluenceType(Enum):
    """
    Enumeration of latent influence types.
    
    Each type represents a different way that unconscious factors
    can influence conscious decision-making and transitions.
    """
    
    REWARD_BIAS = "reward_bias"
    """Scales reward signals: r' = ρ · r"""
    
    THREAT_PRIOR = "threat_prior"
    """Prior probability of threat: P(threat) = σ(π + evidence)"""
    
    TEMPORAL_DISCOUNT = "temporal_discount"
    """Discounts future rewards: V = Σ γ^t r_t or V = A/(1+kD)"""
    
    LEARNING_RATE = "learning_rate"
    """Speed of value updating: Q ← Q + α · δ"""
    
    EXPLORATION_BIAS = "exploration_bias"
    """Exploration vs exploitation: P(a) ∝ exp(β · Q_a)"""
    
    ATTENTION_WEIGHT = "attention_weight"
    """Selective attention to features: f' = ω ⊙ f"""
    
    EFFORT_SENSITIVITY = "effort_sensitivity"
    """Sensitivity to effort costs: V = R / (E+1)^s"""


@dataclass(frozen=True)
class LatentParameters:
    """
    Container for latent influence parameters.
    
    Attributes:
        value: The parameter value
        bounds: (min, max) bounds for the parameter
        learnable: Whether this parameter can be updated during learning
    """
    
    value: float
    bounds: tuple[float, float] = field(default=(-float("inf"), float("inf")))
    learnable: bool = False
    
    def __post_init__(self) -> None:
        """Validate parameter value is within bounds."""
        if not self.bounds[0] <= self.value <= self.bounds[1]:
            raise ValueError(
                f"Parameter value {self.value} is outside bounds {self.bounds}"
            )
    
    def clip(self, new_value: float) -> LatentParameters:
        """Return new LatentParameters with clipped value."""
        clipped = max(self.bounds[0], min(self.bounds[1], new_value))
        return LatentParameters(
            value=clipped,
            bounds=self.bounds,
            learnable=self.learnable,
        )


@dataclass
class ThoughtNode:
    """
    Represents a conscious mental state at a specific moment.
    
    A ThoughtNode captures the observable/conscious aspects of a mental
    state, including emotional valence, cognitive content, situational
    context, and other features encoded as a numerical vector.
    
    Attributes:
        id: Unique identifier (auto-generated UUID if not provided)
        features: Feature vector encoding the state (immutable after creation)
        timestamp: Optional time index
        metadata: Arbitrary key-value metadata (descriptions, tags, etc.)
    
    Example:
        >>> node = ThoughtNode(
        ...     features=[0.7, -0.3, 0.5],  # [valence, arousal, engagement]
        ...     metadata={"description": "Feeling anxious about deadline"}
        ... )
        >>> node.features
        array([0.7, -0.3, 0.5])
    """
    
    features: NDArray[np.floating[Any]]
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    # Internal: cached values for Q-learning
    _value: float = field(default=0.0, repr=False, compare=False)
    
    def __post_init__(self) -> None:
        """Convert features to numpy array and make immutable."""
        # Convert to numpy array
        features_array = np.asarray(self.features, dtype=np.float64)
        # Make immutable by setting writeable flag
        features_array.flags.writeable = False
        # Use object.__setattr__ to bypass frozen-like behavior
        object.__setattr__(self, "features", features_array)
    
    @property
    def n_features(self) -> int:
        """Number of features in the feature vector."""
        return len(self.features)
    
    @property
    def value(self) -> float:
        """Estimated value of this node (for RL)."""
        return self._value
    
    def set_value(self, value: float) -> None:
        """Set the estimated value of this node."""
        self._value = value
    
    def distance(
        self,
        other: ThoughtNode,
        metric: str = "euclidean",
    ) -> float:
        """
        Compute distance to another ThoughtNode.
        
        Args:
            other: Another ThoughtNode
            metric: Distance metric ("euclidean", "cosine", "manhattan")
        
        Returns:
            Distance value
        
        Raises:
            ValueError: If feature dimensions don't match or unknown metric
        """
        if self.n_features != other.n_features:
            raise ValueError(
                f"Feature dimension mismatch: {self.n_features} vs {other.n_features}"
            )
        
        diff = self.features - other.features
        
        if metric == "euclidean":
            return float(np.sqrt(np.sum(diff**2)))
        elif metric == "manhattan":
            return float(np.sum(np.abs(diff)))
        elif metric == "cosine":
            norm_self = np.linalg.norm(self.features)
            norm_other = np.linalg.norm(other.features)
            if norm_self == 0 or norm_other == 0:
                return 1.0  # Maximum distance for zero vectors
            similarity = np.dot(self.features, other.features) / (norm_self * norm_other)
            return float(1.0 - similarity)
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "features": self.features.tolist(),
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "_value": self._value,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThoughtNode:
        """Deserialize from dictionary."""
        node = cls(
            id=data["id"],
            features=data["features"],
            timestamp=data.get("timestamp"),
            metadata=data.get("metadata", {}),
        )
        node._value = data.get("_value", 0.0)
        return node
    
    def __hash__(self) -> int:
        """Hash based on id for use in sets/dicts."""
        return hash(self.id)
    
    def __eq__(self, other: object) -> bool:
        """Equality based on id."""
        if not isinstance(other, ThoughtNode):
            return NotImplemented
        return self.id == other.id


@dataclass
class LatentNode:
    """
    Represents a latent factor influencing transitions (Ghost Node).
    
    LatentNodes model unconscious factors that are not directly observable
    but influence decision-making and state transitions. These include
    biases, priors, and dispositional tendencies.
    
    The term "Ghost Node" emphasizes that these factors:
    1. Are not consciously accessible to the agent
    2. Invisibly shape transition probabilities and value computations
    3. May represent stable traits or transient states
    
    Attributes:
        id: Unique identifier
        influence_type: Type of influence (InfluenceType enum)
        parameters: Influence parameters (LatentParameters)
        latent_state: Optional latent state vector
        metadata: Arbitrary key-value metadata
    
    Example:
        >>> reward_bias = LatentNode(
        ...     influence_type=InfluenceType.REWARD_BIAS,
        ...     parameters=LatentParameters(value=0.5, bounds=(0, 1)),
        ...     metadata={"description": "Reduced reward sensitivity (anhedonia)"}
        ... )
    """
    
    influence_type: InfluenceType
    parameters: LatentParameters
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    latent_state: NDArray[np.floating[Any]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        """Convert latent_state to numpy array if provided."""
        if self.latent_state is not None:
            state_array = np.asarray(self.latent_state, dtype=np.float64)
            state_array.flags.writeable = False
            object.__setattr__(self, "latent_state", state_array)
    
    @property
    def value(self) -> float:
        """Get the parameter value."""
        return self.parameters.value
    
    def apply_influence(
        self,
        input_value: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """
        Apply this latent influence to a value.
        
        The effect depends on the influence type:
        - REWARD_BIAS: Multiplies input by parameter value
        - THREAT_PRIOR: Adds bias to threat probability
        - TEMPORAL_DISCOUNT: Applies hyperbolic discounting
        - LEARNING_RATE: Returns parameter value (used externally)
        - EXPLORATION_BIAS: Returns parameter value (used externally)
        - ATTENTION_WEIGHT: Multiplies input by parameter value
        - EFFORT_SENSITIVITY: Applies effort discounting formula
        
        Args:
            input_value: The value to modify
            context: Optional context dict (e.g., {"delay": 5, "effort": 3})
        
        Returns:
            Modified value
        """
        context = context or {}
        param = self.parameters.value
        
        if self.influence_type == InfluenceType.REWARD_BIAS:
            # r' = ρ · r
            return param * input_value
        
        elif self.influence_type == InfluenceType.THREAT_PRIOR:
            # Sigmoid with prior bias
            return 1.0 / (1.0 + np.exp(-(param + input_value)))
        
        elif self.influence_type == InfluenceType.TEMPORAL_DISCOUNT:
            # Hyperbolic: V = A / (1 + k·D)
            delay = context.get("delay", 1.0)
            return input_value / (1.0 + param * delay)
        
        elif self.influence_type == InfluenceType.EFFORT_SENSITIVITY:
            # V = R / (E + 1)^s
            effort = context.get("effort", 0.0)
            return input_value / ((effort + 1.0) ** param)
        
        elif self.influence_type in (
            InfluenceType.LEARNING_RATE,
            InfluenceType.EXPLORATION_BIAS,
            InfluenceType.ATTENTION_WEIGHT,
        ):
            # These return the parameter value directly
            # The caller uses them as coefficients
            return param
        
        else:
            return input_value
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "influence_type": self.influence_type.value,
            "parameters": {
                "value": self.parameters.value,
                "bounds": self.parameters.bounds,
                "learnable": self.parameters.learnable,
            },
            "latent_state": (
                self.latent_state.tolist() if self.latent_state is not None else None
            ),
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatentNode:
        """Deserialize from dictionary."""
        return cls(
            id=data["id"],
            influence_type=InfluenceType(data["influence_type"]),
            parameters=LatentParameters(**data["parameters"]),
            latent_state=data.get("latent_state"),
            metadata=data.get("metadata", {}),
        )
    
    def __hash__(self) -> int:
        """Hash based on id for use in sets/dicts."""
        return hash(self.id)
    
    def __eq__(self, other: object) -> bool:
        """Equality based on id."""
        if not isinstance(other, LatentNode):
            return NotImplemented
        return self.id == other.id
