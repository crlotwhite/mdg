"""
Depression (Major Depressive Disorder) phenotype.

Models characteristic decision-making patterns in depression:
- Reduced reward sensitivity (anhedonia)
- Increased cost/punishment sensitivity
- Pessimistic learning bias (enhanced learning from negative outcomes)
- Reduced decision engagement (low inverse temperature)

References:
    - Eshel, N., & Roiser, J. P. (2010). Reward and punishment in depression.
    - Huys, Q. J., et al. (2013). Mapping anhedonia to reinforcement learning.
    - Pizzagalli, D. A. (2014). Depression and anhedonia.
"""

from __future__ import annotations

from mdg.core.parameters import TransitionParameters, LearningParameters
from mdg.phenotypes.base import (
    PsychiatricPhenotype,
    PhenotypeSeverity,
    PhenotypeDescription,
)


class DepressionProfile(PsychiatricPhenotype):
    """
    Depression phenotype parameter preset.
    
    Models the decision-making characteristics commonly observed
    in Major Depressive Disorder:
    
    1. **Anhedonia**: Reduced sensitivity to rewards and positive
       outcomes. Implemented via reduced reward_sensitivity.
    
    2. **Negative Bias**: Enhanced sensitivity to punishments and
       negative outcomes. Implemented via increased cost_sensitivity
       and asymmetric learning (α- > α+).
    
    3. **Psychomotor Slowing**: Reduced engagement with decisions,
       potentially reflecting motivational deficits.
       Implemented via reduced inverse_temperature.
    
    4. **Temporal Processing**: Some evidence of altered temporal
       discounting, though less consistent than in ADHD.
    
    Warning:
        This is a simplified computational model for research purposes.
        Depression is highly heterogeneous with distinct subtypes
        (melancholic, atypical, etc.) that may show different patterns.
    
    Example:
        >>> profile = DepressionProfile(severity=PhenotypeSeverity.SEVERE)
        >>> params = profile.get_transition_parameters()
        >>> print(f"Reward sensitivity: {params.reward_sensitivity}")
        Reward sensitivity: 0.49
        >>> learning = profile.get_learning_parameters()
        >>> print(f"α+ = {learning.learning_rate_positive:.2f}")
        α+ = 0.07
    """
    
    # Base parameter values (moderate severity)
    BASE_DISCOUNT_FACTOR = 0.9  # Relatively preserved
    BASE_HYPERBOLIC_K = 0.05  # Low hyperbolic discounting
    BASE_INVERSE_TEMPERATURE = 2.0  # Reduced engagement
    BASE_REWARD_SENSITIVITY = 0.7  # Anhedonia
    BASE_EFFORT_SENSITIVITY = 1.4  # Enhanced effort avoidance (psychomotor slowing)
    
    BASE_LEARNING_RATE_POSITIVE = 0.08  # Reduced for rewards
    BASE_LEARNING_RATE_NEGATIVE = 0.18  # Enhanced for punishments
    
    def __init__(
        self,
        severity: PhenotypeSeverity = PhenotypeSeverity.MODERATE,
    ) -> None:
        """
        Initialize Depression phenotype.
        
        Args:
            severity: Symptom severity (MILD, MODERATE, SEVERE)
        """
        super().__init__(severity)
    
    @property
    def description(self) -> PhenotypeDescription:
        """Get Depression phenotype description."""
        return PhenotypeDescription(
            name="Major Depressive Disorder",
            abbreviation="MDD",
            description=(
                "A mood disorder characterized by persistent sadness, "
                "loss of interest (anhedonia), and cognitive changes. "
                "Computationally modeled as reduced reward sensitivity, "
                "enhanced negative learning, and altered decision engagement."
            ),
            key_features=[
                "Reduced reward sensitivity (anhedonia)",
                "Enhanced punishment/cost sensitivity",
                "Pessimistic learning bias (α- > α+)",
                "Reduced decision engagement",
            ],
            citations=[
                "Eshel & Roiser (2010). Reward and punishment in depression.",
                "Huys et al. (2013). Mapping anhedonia to reinforcement learning.",
                "Pizzagalli (2014). Depression and anhedonia.",
            ],
        )
    
    def get_transition_parameters(self) -> TransitionParameters:
        """
        Get Depression transition parameters.
        
        Returns parameters reflecting:
        - Reduced reward sensitivity (anhedonia)
        - Increased cost sensitivity
        - Lower inverse temperature (reduced engagement)
        """
        reward_sens = self._inverse_severity_multiplier(
            self.BASE_REWARD_SENSITIVITY, scale=0.3
        )
        reward_sens = max(0.3, reward_sens)  # Floor to prevent zero
        
        effort_sens = self._severity_multiplier(
            self.BASE_EFFORT_SENSITIVITY, scale=0.25
        )
        
        inv_temp = self._inverse_severity_multiplier(
            self.BASE_INVERSE_TEMPERATURE, scale=0.3
        )
        inv_temp = max(0.5, inv_temp)  # Ensure positive
        
        return TransitionParameters(
            reward_sensitivity=reward_sens,
            effort_sensitivity=effort_sens,
            discount_factor=self.BASE_DISCOUNT_FACTOR,
            inverse_temperature=inv_temp,
            hyperbolic_k=self.BASE_HYPERBOLIC_K,
        )
    
    def get_learning_parameters(self) -> LearningParameters:
        """
        Get Depression learning parameters.
        
        Returns parameters reflecting pessimistic learning bias:
        - Reduced learning from positive outcomes
        - Enhanced learning from negative outcomes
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
