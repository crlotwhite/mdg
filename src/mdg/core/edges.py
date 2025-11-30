"""
Edge classes for the Memorial Decision Graph.

This module defines:
- DecisionEdge: Transitions between nodes
- EdgeType: Types of edges
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mdg.core.parameters import TransitionParameters


class EdgeType(Enum):
    """
    Types of edges in the Memorial Decision Graph.
    
    Each type represents a different kind of transition or influence.
    """
    
    ACTION = "action"
    """Deliberate choice or action taken by the agent."""
    
    DRIFT = "drift"
    """Spontaneous/automatic transition without deliberate choice."""
    
    INFLUENCE = "influence"
    """Latent node influence on a thought node."""
    
    MODULATION = "modulation"
    """Latent node modulation of an edge's properties."""


@dataclass
class DecisionEdge:
    """
    Represents a transition between nodes in the MDG.
    
    DecisionEdges capture the possible transitions from one mental state
    to another, along with the associated rewards, costs, and uncertainties.
    
    Attributes:
        source_id: Source node ID
        target_id: Target node ID
        reward: Immediate reward for this transition
        cost: Cost of transition (effort, risk, etc.)
        uncertainty: Uncertainty level of the outcome
        probability: Fixed transition probability (None if computed dynamically)
        edge_type: Type of edge (ACTION, DRIFT, etc.)
        metadata: Arbitrary metadata (action name, description)
    
    Example:
        >>> edge = DecisionEdge(
        ...     source_id="state_1",
        ...     target_id="state_2",
        ...     reward=5.0,
        ...     cost=2.0,
        ...     metadata={"action": "complete_task"}
        ... )
        >>> edge.net_value
        3.0
    """
    
    source_id: str
    target_id: str
    reward: float = 0.0
    cost: float = 0.0
    uncertainty: float = 0.0
    probability: float | None = None
    edge_type: EdgeType = EdgeType.ACTION
    metadata: dict[str, Any] = field(default_factory=dict)
    
    # Internal: Q-value for this edge
    _q_value: float = field(default=0.0, repr=False, compare=False)
    
    def __post_init__(self) -> None:
        """Validate edge properties."""
        if self.probability is not None and not 0.0 <= self.probability <= 1.0:
            raise ValueError(f"Probability must be in [0, 1], got {self.probability}")
        if self.cost < 0:
            raise ValueError(f"Cost must be non-negative, got {self.cost}")
        if self.uncertainty < 0:
            raise ValueError(f"Uncertainty must be non-negative, got {self.uncertainty}")
    
    @property
    def key(self) -> tuple[str, str]:
        """Return (source_id, target_id) tuple for use as dict key."""
        return (self.source_id, self.target_id)
    
    @property
    def net_value(self) -> float:
        """Compute reward minus cost."""
        return self.reward - self.cost
    
    @property
    def q_value(self) -> float:
        """Get the Q-value for this edge."""
        return self._q_value
    
    def set_q_value(self, value: float) -> None:
        """Set the Q-value for this edge."""
        self._q_value = value
    
    def compute_q_value(
        self,
        target_value: float,
        params: TransitionParameters,
    ) -> float:
        """
        Compute Q-value for this edge given parameters.
        
        The Q-value is computed as:
            Q = ρ·r - c - λ·u + γ·V(target)
        
        Where:
            ρ = reward sensitivity
            r = reward
            c = cost
            λ = uncertainty aversion
            u = uncertainty
            γ = discount factor
            V(target) = value of target node
        
        Args:
            target_value: Estimated value of the target node
            params: Transition parameters
        
        Returns:
            Computed Q-value
        """
        # Apply reward sensitivity
        effective_reward = params.reward_sensitivity * self.reward
        
        # Apply effort sensitivity to cost
        effective_cost = self.cost * params.effort_sensitivity
        
        # Uncertainty penalty
        uncertainty_penalty = params.uncertainty_aversion * self.uncertainty
        
        # Discounted future value
        future_value = params.discount_factor * target_value
        
        q = effective_reward - effective_cost - uncertainty_penalty + future_value
        return q
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "reward": self.reward,
            "cost": self.cost,
            "uncertainty": self.uncertainty,
            "probability": self.probability,
            "edge_type": self.edge_type.value,
            "metadata": self.metadata,
            "_q_value": self._q_value,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionEdge:
        """Deserialize from dictionary."""
        edge = cls(
            source_id=data["source_id"],
            target_id=data["target_id"],
            reward=data.get("reward", 0.0),
            cost=data.get("cost", 0.0),
            uncertainty=data.get("uncertainty", 0.0),
            probability=data.get("probability"),
            edge_type=EdgeType(data.get("edge_type", "action")),
            metadata=data.get("metadata", {}),
        )
        edge._q_value = data.get("_q_value", 0.0)
        return edge
    
    def __hash__(self) -> int:
        """Hash based on source and target IDs."""
        return hash((self.source_id, self.target_id))
    
    def __eq__(self, other: object) -> bool:
        """Equality based on source and target IDs."""
        if not isinstance(other, DecisionEdge):
            return NotImplemented
        return self.source_id == other.source_id and self.target_id == other.target_id
