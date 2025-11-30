"""
Parameter containers for the Memorial Decision Graph.

This module defines:
- TransitionParameters: Parameters governing transition computation
- LearningParameters: Parameters governing learning updates
- GraphParameters: Combined container for all parameters
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mdg.phenotypes.base import BasePhenotype


@dataclass
class TransitionParameters:
    """
    Parameters governing transition probability computation.
    
    These parameters control how the agent evaluates and selects
    transitions between mental states.
    
    Attributes:
        reward_sensitivity: Scaling factor for rewards (ρ). Default 1.0.
            Lower values indicate anhedonia or reduced reward processing.
        
        discount_factor: Exponential discount factor (γ). Default 0.99.
            Values closer to 1 indicate more patience for delayed rewards.
        
        hyperbolic_k: Hyperbolic discounting parameter (k). Default 0.0.
            Higher values indicate steeper discounting of delayed rewards.
            If > 0, hyperbolic discounting is used instead of exponential.
        
        inverse_temperature: Softmax temperature inverse (β). Default 1.0.
            Higher values make choices more deterministic (exploitation).
            Lower values increase exploration/randomness.
        
        effort_sensitivity: Sensitivity to effort costs (s). Default 1.0.
            Higher values indicate stronger avoidance of effortful options.
        
        uncertainty_aversion: Penalty coefficient for uncertainty (λ). Default 0.5.
            Higher values indicate stronger avoidance of uncertain options.
        
        threat_prior: Prior probability of threat (π_threat). Default 0.2.
            Higher values indicate tendency to expect threats.
    
    Example:
        >>> params = TransitionParameters(
        ...     reward_sensitivity=0.5,  # Reduced (depression)
        ...     effort_sensitivity=2.0,  # Elevated (depression)
        ... )
    """
    
    # Reward processing
    reward_sensitivity: float = 1.0
    
    # Temporal discounting
    discount_factor: float = 0.99
    hyperbolic_k: float = 0.0
    
    # Exploration
    inverse_temperature: float = 1.0
    
    # Cost processing
    effort_sensitivity: float = 1.0
    uncertainty_aversion: float = 0.5
    
    # Threat/safety
    threat_prior: float = 0.2
    
    def __post_init__(self) -> None:
        """Validate parameters."""
        if not 0 <= self.discount_factor <= 1:
            raise ValueError(f"discount_factor must be in [0, 1], got {self.discount_factor}")
        if self.inverse_temperature < 0:
            raise ValueError(f"inverse_temperature must be >= 0, got {self.inverse_temperature}")
        if self.reward_sensitivity < 0:
            raise ValueError(f"reward_sensitivity must be >= 0, got {self.reward_sensitivity}")
    
    def with_updates(self, **kwargs: Any) -> TransitionParameters:
        """Return a copy with updated values."""
        current = {
            "reward_sensitivity": self.reward_sensitivity,
            "discount_factor": self.discount_factor,
            "hyperbolic_k": self.hyperbolic_k,
            "inverse_temperature": self.inverse_temperature,
            "effort_sensitivity": self.effort_sensitivity,
            "uncertainty_aversion": self.uncertainty_aversion,
            "threat_prior": self.threat_prior,
        }
        current.update(kwargs)
        return TransitionParameters(**current)
    
    def to_dict(self) -> dict[str, float]:
        """Serialize to dictionary."""
        return {
            "reward_sensitivity": self.reward_sensitivity,
            "discount_factor": self.discount_factor,
            "hyperbolic_k": self.hyperbolic_k,
            "inverse_temperature": self.inverse_temperature,
            "effort_sensitivity": self.effort_sensitivity,
            "uncertainty_aversion": self.uncertainty_aversion,
            "threat_prior": self.threat_prior,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransitionParameters:
        """Deserialize from dictionary."""
        return cls(**data)


@dataclass
class LearningParameters:
    """
    Parameters governing learning and value updates.
    
    These parameters control how the agent learns from experience
    and updates its value estimates.
    
    Attributes:
        learning_rate_positive: Learning rate for positive prediction errors (α+).
            Default 0.1. Controls speed of learning from better-than-expected outcomes.
        
        learning_rate_negative: Learning rate for negative prediction errors (α-).
            Default 0.1. Controls speed of learning from worse-than-expected outcomes.
        
        learning_rate_safety: Learning rate for safety learning.
            Default 0.1. Controls extinction of threat associations.
        
        eligibility_decay: Decay rate for eligibility traces (λ in TD(λ)).
            Default 0.9. Higher values give more credit to earlier actions.
    
    Example:
        >>> params = LearningParameters(
        ...     learning_rate_positive=0.05,  # Reduced (depression)
        ...     learning_rate_negative=0.15,  # Preserved/elevated
        ... )
    """
    
    # Learning rates
    learning_rate_positive: float = 0.1
    learning_rate_negative: float = 0.1
    learning_rate_safety: float = 0.1
    
    # Eligibility traces
    eligibility_decay: float = 0.9
    
    def __post_init__(self) -> None:
        """Validate parameters."""
        if not 0 <= self.learning_rate_positive <= 1:
            raise ValueError(
                f"learning_rate_positive must be in [0, 1], got {self.learning_rate_positive}"
            )
        if not 0 <= self.learning_rate_negative <= 1:
            raise ValueError(
                f"learning_rate_negative must be in [0, 1], got {self.learning_rate_negative}"
            )
        if not 0 <= self.eligibility_decay <= 1:
            raise ValueError(
                f"eligibility_decay must be in [0, 1], got {self.eligibility_decay}"
            )
    
    @property
    def learning_rate(self) -> float:
        """Get symmetric learning rate (average of positive and negative)."""
        return (self.learning_rate_positive + self.learning_rate_negative) / 2
    
    def get_learning_rate(self, prediction_error: float) -> float:
        """Get appropriate learning rate based on prediction error sign."""
        if prediction_error >= 0:
            return self.learning_rate_positive
        return self.learning_rate_negative
    
    def with_updates(self, **kwargs: Any) -> LearningParameters:
        """Return a copy with updated values."""
        current = {
            "learning_rate_positive": self.learning_rate_positive,
            "learning_rate_negative": self.learning_rate_negative,
            "learning_rate_safety": self.learning_rate_safety,
            "eligibility_decay": self.eligibility_decay,
        }
        current.update(kwargs)
        return LearningParameters(**current)
    
    def to_dict(self) -> dict[str, float]:
        """Serialize to dictionary."""
        return {
            "learning_rate_positive": self.learning_rate_positive,
            "learning_rate_negative": self.learning_rate_negative,
            "learning_rate_safety": self.learning_rate_safety,
            "eligibility_decay": self.eligibility_decay,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearningParameters:
        """Deserialize from dictionary."""
        return cls(**data)


@dataclass
class GraphParameters:
    """
    Combined container for all MDG parameters.
    
    Aggregates transition and learning parameters for convenient
    handling and phenotype application.
    
    Attributes:
        transition: Parameters governing transition computation
        learning: Parameters governing learning updates
    
    Example:
        >>> params = GraphParameters.from_phenotype(ADHDProfile())
        >>> params.transition.reward_sensitivity
        0.5
    """
    
    transition: TransitionParameters = field(default_factory=TransitionParameters)
    learning: LearningParameters = field(default_factory=LearningParameters)
    
    @classmethod
    def from_phenotype(cls, phenotype: BasePhenotype) -> GraphParameters:
        """
        Create parameters from a phenotype preset.
        
        Args:
            phenotype: A psychiatric phenotype (e.g., ADHDProfile)
        
        Returns:
            GraphParameters configured for the phenotype
        """
        return cls(
            transition=phenotype.get_transition_parameters(),
            learning=phenotype.get_learning_parameters(),
        )
    
    def with_updates(
        self,
        transition: dict[str, Any] | None = None,
        learning: dict[str, Any] | None = None,
    ) -> GraphParameters:
        """Return a copy with updated parameters."""
        new_transition = self.transition
        new_learning = self.learning
        
        if transition:
            new_transition = self.transition.with_updates(**transition)
        if learning:
            new_learning = self.learning.with_updates(**learning)
        
        return GraphParameters(transition=new_transition, learning=new_learning)
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "transition": self.transition.to_dict(),
            "learning": self.learning.to_dict(),
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphParameters:
        """Deserialize from dictionary."""
        return cls(
            transition=TransitionParameters.from_dict(data.get("transition", {})),
            learning=LearningParameters.from_dict(data.get("learning", {})),
        )
