"""
MDG - Memorial Decision Graph

A Python library for computational psychiatry research and education.
Represents human thought and decision processes as directed graphs with
psychiatric phenotype presets.

⚠️ DISCLAIMER: This library is for EDUCATIONAL and RESEARCH purposes only.
It must NOT be used for clinical diagnosis, treatment planning, or any
medical decision-making.

Example:
    >>> from mdg import MemorialDecisionGraph, ThoughtNode, ADHDProfile
    >>> graph = MemorialDecisionGraph()
    >>> start = graph.add_thought(features=[0.5, 0.3, 0.7])
    >>> end = graph.add_thought(features=[0.8, 0.2, 0.4])
    >>> graph.add_edge(start, end, reward=1.0)
"""

from mdg.core.nodes import ThoughtNode, LatentNode, InfluenceType, LatentParameters
from mdg.core.edges import DecisionEdge, EdgeType
from mdg.core.graph import MemorialDecisionGraph
from mdg.core.trajectory import Trajectory, Episode, Step
from mdg.core.parameters import (
    TransitionParameters,
    LearningParameters,
    GraphParameters,
)
from mdg.phenotypes import (
    PhenotypeSeverity,
    PsychiatricPhenotype,
    ADHDProfile,
    DepressionProfile,
    AnxietyProfile,
)
from mdg.backends import get_backend, BackendRegistry

__version__ = "0.1.0"
__author__ = "MDG Contributors"

__all__ = [
    # Core classes
    "ThoughtNode",
    "LatentNode",
    "InfluenceType",
    "LatentParameters",
    "DecisionEdge",
    "EdgeType",
    "MemorialDecisionGraph",
    "Trajectory",
    "Episode",
    "Step",
    # Parameters
    "TransitionParameters",
    "LearningParameters",
    "GraphParameters",
    # Phenotypes
    "PhenotypeSeverity",
    "PsychiatricPhenotype",
    "ADHDProfile",
    "DepressionProfile",
    "AnxietyProfile",
    # Backends
    "get_backend",
    "BackendRegistry",
    # Version
    "__version__",
]
