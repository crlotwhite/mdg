"""
Base phenotype interface and common utilities.

Provides the abstract base class for psychiatric phenotypes
and shared functionality.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from mdg.core.parameters import (
    TransitionParameters,
    LearningParameters,
    GraphParameters,
)


class PhenotypeSeverity(Enum):
    """
    Severity levels for psychiatric phenotypes.
    
    Used to modulate parameter values based on symptom severity.
    
    Attributes:
        MILD: Subclinical or mild symptoms
        MODERATE: Moderate symptom presentation
        SEVERE: Severe symptom presentation
    """
    
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


@dataclass
class PhenotypeDescription:
    """
    Human-readable description of a phenotype.
    
    Attributes:
        name: Full name of the condition
        abbreviation: Short form (e.g., "ADHD")
        description: Brief clinical description
        key_features: List of key computational features
        citations: Relevant research citations
    """
    
    name: str
    abbreviation: str
    description: str
    key_features: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)


class PsychiatricPhenotype(ABC):
    """
    Abstract base class for psychiatric phenotypes.
    
    Each phenotype provides parameter presets that model
    characteristic decision-making patterns associated
    with specific psychiatric conditions.
    
    Warning:
        These models are simplifications for research purposes.
        Real psychiatric conditions are far more complex and
        heterogeneous than these parameter presets suggest.
    
    Example:
        >>> class CustomPhenotype(PsychiatricPhenotype):
        ...     @property
        ...     def description(self) -> PhenotypeDescription:
        ...         return PhenotypeDescription(
        ...             name="Custom Condition",
        ...             abbreviation="CC",
        ...             description="A custom phenotype"
        ...         )
        ...     
        ...     def get_transition_parameters(self) -> TransitionParameters:
        ...         return TransitionParameters()
    """
    
    def __init__(
        self,
        severity: PhenotypeSeverity = PhenotypeSeverity.MODERATE,
    ) -> None:
        """
        Initialize phenotype with severity level.
        
        Args:
            severity: Symptom severity level
        """
        self._severity = severity
    
    @property
    def severity(self) -> PhenotypeSeverity:
        """Current severity level."""
        return self._severity
    
    @severity.setter
    def severity(self, value: PhenotypeSeverity) -> None:
        """Set severity level."""
        self._severity = value
    
    @property
    @abstractmethod
    def description(self) -> PhenotypeDescription:
        """Get phenotype description."""
        pass
    
    @abstractmethod
    def get_transition_parameters(self) -> TransitionParameters:
        """
        Get transition parameters for this phenotype.
        
        Returns parameters that model how decisions are made,
        including reward sensitivity, discounting, and
        decision temperature.
        
        Returns:
            TransitionParameters configured for this phenotype
        """
        pass
    
    @abstractmethod
    def get_learning_parameters(self) -> LearningParameters:
        """
        Get learning parameters for this phenotype.
        
        Returns parameters that model how experiences
        update value estimates, including learning rates
        and asymmetric learning.
        
        Returns:
            LearningParameters configured for this phenotype
        """
        pass
    
    def get_graph_parameters(self) -> GraphParameters:
        """
        Get combined graph parameters.
        
        Returns:
            GraphParameters with transition and learning settings
        """
        return GraphParameters(
            transition=self.get_transition_parameters(),
            learning=self.get_learning_parameters(),
        )
    
    def _severity_multiplier(self, base: float, scale: float = 0.3) -> float:
        """
        Apply severity-based scaling to a parameter.
        
        Args:
            base: Base parameter value
            scale: How much severity affects the value (0-1)
        
        Returns:
            Scaled parameter value
        """
        multipliers = {
            PhenotypeSeverity.MILD: 1.0 - scale,
            PhenotypeSeverity.MODERATE: 1.0,
            PhenotypeSeverity.SEVERE: 1.0 + scale,
        }
        return base * multipliers[self._severity]
    
    def _inverse_severity_multiplier(self, base: float, scale: float = 0.3) -> float:
        """
        Apply inverse severity-based scaling (higher severity = lower value).
        
        Args:
            base: Base parameter value
            scale: How much severity affects the value (0-1)
        
        Returns:
            Scaled parameter value
        """
        multipliers = {
            PhenotypeSeverity.MILD: 1.0 + scale,
            PhenotypeSeverity.MODERATE: 1.0,
            PhenotypeSeverity.SEVERE: 1.0 - scale,
        }
        return base * multipliers[self._severity]
    
    def to_dict(self) -> dict[str, Any]:
        """
        Convert phenotype to dictionary representation.
        
        Returns:
            Dictionary with phenotype configuration
        """
        trans = self.get_transition_parameters()
        learn = self.get_learning_parameters()
        return {
            "phenotype": self.description.abbreviation,
            "name": self.description.name,
            "severity": self._severity.value,
            "transition_parameters": trans.to_dict(),
            "learning_parameters": learn.to_dict(),
        }
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"severity={self._severity.value})"
        )
