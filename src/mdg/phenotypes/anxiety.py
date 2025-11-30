"""
Anxiety (Generalized Anxiety Disorder) phenotype.

Models characteristic decision-making patterns in anxiety:
- Heightened threat/cost sensitivity
- Uncertainty aversion (high inverse temperature for avoidance)
- Enhanced negative learning and difficulty unlearning threat
- Excessive future-oriented worry (altered temporal processing)

References:
    - Bishop, S. J. (2007). Neurocognitive mechanisms of anxiety.
    - Hartley, C. A., & Phelps, E. A. (2012). Anxiety and decision-making.
    - Browning, M., et al. (2015). Anxious individuals have difficulty
      learning the causal statistics of aversive environments.
"""

from __future__ import annotations

from mdg.core.parameters import TransitionParameters, LearningParameters
from mdg.phenotypes.base import (
    PsychiatricPhenotype,
    PhenotypeSeverity,
    PhenotypeDescription,
)


class AnxietyProfile(PsychiatricPhenotype):
    """
    Anxiety phenotype parameter preset.
    
    Models the decision-making characteristics commonly observed
    in Generalized Anxiety Disorder and related conditions:
    
    1. **Threat Hypersensitivity**: Enhanced sensitivity to potential
       costs, losses, and threats. Implemented via increased
       cost_sensitivity and uncertainty_weight.
    
    2. **Risk Aversion**: Preference for safe options even at the
       expense of potential rewards. Implemented via high inverse
       temperature (more deterministic avoidance).
    
    3. **Difficulty with Safety Learning**: Reduced ability to learn
       that previously threatening situations are now safe.
       Implemented via asymmetric learning where threat learning
       exceeds safety learning.
    
    4. **Future-Oriented Worry**: Enhanced consideration of future
       negative outcomes. Implemented via high discount factor
       for negative outcomes.
    
    Warning:
        This is a simplified computational model for research purposes.
        Anxiety disorders are heterogeneous (GAD, social anxiety, panic,
        phobias) with distinct computational signatures.
    
    Example:
        >>> profile = AnxietyProfile(severity=PhenotypeSeverity.MODERATE)
        >>> params = profile.get_transition_parameters()
        >>> print(f"Cost sensitivity: {params.cost_sensitivity}")
        Cost sensitivity: 1.5
        >>> print(f"Inverse temperature: {params.inverse_temperature}")
        Inverse temperature: 5.0
    """
    
    # Base parameter values (moderate severity)
    BASE_DISCOUNT_FACTOR = 0.92  # High - future threats loom large
    BASE_HYPERBOLIC_K = 0.02  # Low hyperbolic discounting for threats
    BASE_INVERSE_TEMPERATURE = 5.0  # High - deterministic avoidance
    BASE_REWARD_SENSITIVITY = 0.9  # Slightly reduced
    BASE_EFFORT_SENSITIVITY = 1.5  # High avoidance of effortful options
    BASE_UNCERTAINTY_AVERSION = 0.8  # High uncertainty aversion
    
    BASE_LEARNING_RATE_POSITIVE = 0.08  # Reduced safety learning
    BASE_LEARNING_RATE_NEGATIVE = 0.2  # Enhanced threat learning
    
    def __init__(
        self,
        severity: PhenotypeSeverity = PhenotypeSeverity.MODERATE,
    ) -> None:
        """
        Initialize Anxiety phenotype.
        
        Args:
            severity: Symptom severity (MILD, MODERATE, SEVERE)
        """
        super().__init__(severity)
    
    @property
    def description(self) -> PhenotypeDescription:
        """Get Anxiety phenotype description."""
        return PhenotypeDescription(
            name="Generalized Anxiety Disorder",
            abbreviation="GAD",
            description=(
                "An anxiety disorder characterized by excessive worry, "
                "difficulty controlling worry, and physical symptoms. "
                "Computationally modeled as threat hypersensitivity, "
                "risk aversion, and impaired safety learning."
            ),
            key_features=[
                "Heightened cost/threat sensitivity",
                "Risk aversion (high β for avoidance decisions)",
                "Impaired safety learning (α+ < α- for threats)",
                "High uncertainty aversion",
            ],
            citations=[
                "Bishop (2007). Neurocognitive mechanisms of anxiety.",
                "Hartley & Phelps (2012). Anxiety and decision-making.",
                "Browning et al. (2015). Anxiety and aversive learning.",
            ],
        )
    
    def get_transition_parameters(self) -> TransitionParameters:
        """
        Get Anxiety transition parameters.
        
        Returns parameters reflecting:
        - High cost/threat sensitivity
        - High inverse temperature (deterministic avoidance)
        - High discount factor (future threats matter)
        """
        effort_sens = self._severity_multiplier(
            self.BASE_EFFORT_SENSITIVITY, scale=0.3
        )
        
        reward_sens = self._inverse_severity_multiplier(
            self.BASE_REWARD_SENSITIVITY, scale=0.15
        )
        reward_sens = max(0.5, reward_sens)
        
        inv_temp = self._severity_multiplier(
            self.BASE_INVERSE_TEMPERATURE, scale=0.3
        )
        
        uncertainty = self._severity_multiplier(
            self.BASE_UNCERTAINTY_AVERSION, scale=0.2
        )
        uncertainty = min(1.0, uncertainty)  # Cap at 1.0
        
        return TransitionParameters(
            reward_sensitivity=reward_sens,
            effort_sensitivity=effort_sens,
            discount_factor=self.BASE_DISCOUNT_FACTOR,
            inverse_temperature=inv_temp,
            hyperbolic_k=self.BASE_HYPERBOLIC_K,
            uncertainty_aversion=uncertainty,
        )
    
    def get_learning_parameters(self) -> LearningParameters:
        """
        Get Anxiety learning parameters.
        
        Returns parameters reflecting impaired safety learning:
        - Reduced learning from safety signals
        - Enhanced learning from threat signals
        """
        lr_pos = self._inverse_severity_multiplier(
            self.BASE_LEARNING_RATE_POSITIVE, scale=0.3
        )
        lr_pos = max(0.02, lr_pos)  # Ensure some learning
        
        lr_neg = self._severity_multiplier(
            self.BASE_LEARNING_RATE_NEGATIVE, scale=0.25
        )
        
        return LearningParameters(
            learning_rate_positive=lr_pos,
            learning_rate_negative=lr_neg,
        )
