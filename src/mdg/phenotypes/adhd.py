"""
ADHD (Attention-Deficit/Hyperactivity Disorder) phenotype.

Models characteristic decision-making patterns in ADHD:
- Steep temporal discounting (impulsivity)
- Reduced inverse temperature (more random choices)
- Asymmetric learning (reduced learning from negative outcomes)
- Altered reward sensitivity

References:
    - Sonuga-Barke, E. J. (2005). Causal models of ADHD.
    - Luman, M., Tripp, G., & Scheres, A. (2010). Reward and punishment
      sensitivity in ADHD.
    - Mies, G. W., et al. (2012). Delay discounting in ADHD.
"""

from __future__ import annotations

from mdg.core.parameters import TransitionParameters, LearningParameters
from mdg.phenotypes.base import (
    PsychiatricPhenotype,
    PhenotypeSeverity,
    PhenotypeDescription,
)


class ADHDProfile(PsychiatricPhenotype):
    """
    ADHD phenotype parameter preset.
    
    Models the decision-making characteristics commonly observed
    in Attention-Deficit/Hyperactivity Disorder:
    
    1. **Steep Temporal Discounting**: Future rewards are heavily
       discounted, leading to preference for immediate gratification.
       Implemented via reduced discount_factor and increased hyperbolic_k.
    
    2. **Decision Noise**: More variable, less deterministic choices.
       Implemented via reduced inverse_temperature.
    
    3. **Asymmetric Learning**: Reduced sensitivity to negative outcomes
       relative to positive outcomes. Implemented via asymmetric learning
       rates (α+ > α-).
    
    4. **Altered Reward Processing**: Different sensitivity to rewards
       and costs compared to neurotypical patterns.
    
    Warning:
        This is a simplified computational model for research purposes.
        ADHD is a heterogeneous condition with multiple subtypes and
        significant individual variation.
    
    Example:
        >>> profile = ADHDProfile(severity=PhenotypeSeverity.MODERATE)
        >>> params = profile.get_transition_parameters()
        >>> print(f"Discount factor: {params.discount_factor}")
        Discount factor: 0.7
        >>> print(f"Impulsivity (k): {params.hyperbolic_k}")
        Impulsivity (k): 0.15
    """
    
    # Base parameter values (moderate severity)
    BASE_DISCOUNT_FACTOR = 0.7  # Lower = more impulsive
    BASE_HYPERBOLIC_K = 0.15  # Higher = steeper discounting
    BASE_INVERSE_TEMPERATURE = 2.5  # Lower = more random
    BASE_REWARD_SENSITIVITY = 1.2  # Slightly elevated
    BASE_EFFORT_SENSITIVITY = 0.8  # Slightly reduced effort avoidance
    
    BASE_LEARNING_RATE_POSITIVE = 0.2  # Higher for rewards
    BASE_LEARNING_RATE_NEGATIVE = 0.08  # Lower for punishments
    
    def __init__(
        self,
        severity: PhenotypeSeverity = PhenotypeSeverity.MODERATE,
    ) -> None:
        """
        Initialize ADHD phenotype.
        
        Args:
            severity: Symptom severity (MILD, MODERATE, SEVERE)
        """
        super().__init__(severity)
    
    @property
    def description(self) -> PhenotypeDescription:
        """Get ADHD phenotype description."""
        return PhenotypeDescription(
            name="Attention-Deficit/Hyperactivity Disorder",
            abbreviation="ADHD",
            description=(
                "A neurodevelopmental condition characterized by "
                "inattention, hyperactivity, and impulsivity. "
                "Computationally modeled as steep temporal discounting, "
                "increased decision noise, and asymmetric reinforcement learning."
            ),
            key_features=[
                "Steep temporal discounting (preference for immediate rewards)",
                "Increased decision variability (reduced β)",
                "Asymmetric learning rates (α+ > α-)",
                "Altered reward/cost sensitivity",
            ],
            citations=[
                "Sonuga-Barke (2005). Causal models of ADHD.",
                "Luman et al. (2010). Reward and punishment sensitivity in ADHD.",
                "Mies et al. (2012). Delay discounting in ADHD.",
            ],
        )
    
    def get_transition_parameters(self) -> TransitionParameters:
        """
        Get ADHD transition parameters.
        
        Returns parameters reflecting:
        - Reduced discount factor (more impulsive)
        - Higher hyperbolic k (steeper delay discounting)
        - Lower inverse temperature (more random choices)
        """
        # Severity affects impulsivity more for severe cases
        discount = self._inverse_severity_multiplier(
            self.BASE_DISCOUNT_FACTOR, scale=0.15
        )
        # Clamp to valid range
        discount = max(0.4, min(0.95, discount))
        
        hyperbolic_k = self._severity_multiplier(
            self.BASE_HYPERBOLIC_K, scale=0.4
        )
        
        inv_temp = self._inverse_severity_multiplier(
            self.BASE_INVERSE_TEMPERATURE, scale=0.25
        )
        inv_temp = max(1.0, inv_temp)  # Ensure positive
        
        reward_sens = self._severity_multiplier(
            self.BASE_REWARD_SENSITIVITY, scale=0.2
        )
        
        effort_sens = self._inverse_severity_multiplier(
            self.BASE_EFFORT_SENSITIVITY, scale=0.2
        )
        
        return TransitionParameters(
            reward_sensitivity=reward_sens,
            effort_sensitivity=effort_sens,
            discount_factor=discount,
            inverse_temperature=inv_temp,
            hyperbolic_k=hyperbolic_k,
        )
    
    def get_learning_parameters(self) -> LearningParameters:
        """
        Get ADHD learning parameters.
        
        Returns parameters reflecting asymmetric learning:
        - Higher learning rate for positive outcomes
        - Lower learning rate for negative outcomes
        """
        lr_pos = self._severity_multiplier(
            self.BASE_LEARNING_RATE_POSITIVE, scale=0.2
        )
        
        lr_neg = self._inverse_severity_multiplier(
            self.BASE_LEARNING_RATE_NEGATIVE, scale=0.3
        )
        lr_neg = max(0.02, lr_neg)  # Ensure some learning
        
        return LearningParameters(
            learning_rate_positive=lr_pos,
            learning_rate_negative=lr_neg,
        )
