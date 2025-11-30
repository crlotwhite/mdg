"""
Psychiatric phenotype presets.

Provides pre-configured parameter sets for modeling
different psychiatric conditions in the MDG framework.

Available Phenotypes:
    - ADHDProfile: Attention-Deficit/Hyperactivity Disorder
    - DepressionProfile: Major Depressive Disorder
    - AnxietyProfile: Generalized Anxiety Disorder

Warning:
    These phenotypes are for RESEARCH and EDUCATION purposes only.
    They should NOT be used for clinical diagnosis or treatment decisions.

Example:
    >>> from mdg.phenotypes import ADHDProfile
    >>> profile = ADHDProfile()
    >>> params = profile.get_transition_parameters()
    >>> print(params.discount_factor)  # Higher impulsivity
    0.7
"""

from mdg.phenotypes.adhd import ADHDProfile
from mdg.phenotypes.anxiety import AnxietyProfile
from mdg.phenotypes.base import (
    PhenotypeSeverity,
    PsychiatricPhenotype,
)
from mdg.phenotypes.depression import DepressionProfile

__all__ = [
    "PhenotypeSeverity",
    "PsychiatricPhenotype",
    "ADHDProfile",
    "DepressionProfile",
    "AnxietyProfile",
]
