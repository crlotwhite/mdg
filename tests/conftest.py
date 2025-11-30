"""Test configuration and fixtures."""

import pytest
import numpy as np

from mdg.core.nodes import ThoughtNode, LatentNode, InfluenceType, LatentParameters
from mdg.core.edges import DecisionEdge
from mdg.core.graph import MemorialDecisionGraph
from mdg.core.parameters import TransitionParameters, LearningParameters


@pytest.fixture
def simple_graph() -> MemorialDecisionGraph:
    """Create a simple graph for testing."""
    graph = MemorialDecisionGraph()
    
    # Create nodes
    n1 = graph.add_thought(id="start", features=[0.5, 0.3])
    n2 = graph.add_thought(id="left", features=[0.7, 0.2])
    n3 = graph.add_thought(id="right", features=[0.3, 0.8])
    n4 = graph.add_thought(id="end", features=[0.9, 0.9])
    
    # Create edges
    graph.add_edge(n1, n2, reward=1.0, cost=0.5)
    graph.add_edge(n1, n3, reward=2.0, cost=1.0)
    graph.add_edge(n2, n4, reward=5.0)
    graph.add_edge(n3, n4, reward=3.0)
    
    return graph


@pytest.fixture
def bandit_graph() -> MemorialDecisionGraph:
    """Create a two-armed bandit graph for testing."""
    graph = MemorialDecisionGraph()
    
    # Decision state
    decision = graph.add_thought(id="decision", features=[0.5])
    
    # Two arms
    arm1 = graph.add_thought(id="arm1", features=[0.7])
    arm2 = graph.add_thought(id="arm2", features=[0.3])
    
    # Back to decision (loop)
    graph.add_edge(decision, arm1, reward=1.0, metadata={"arm": 1})
    graph.add_edge(decision, arm2, reward=0.5, metadata={"arm": 2})
    graph.add_edge(arm1, decision, reward=0.0)
    graph.add_edge(arm2, decision, reward=0.0)
    
    return graph


@pytest.fixture
def adhd_params() -> TransitionParameters:
    """Create ADHD-like transition parameters."""
    return TransitionParameters(
        reward_sensitivity=0.5,      # Reduced
        discount_factor=0.8,         # Steeper discounting
        hyperbolic_k=0.1,           # Hyperbolic discounting
        inverse_temperature=0.7,    # More exploration
        effort_sensitivity=0.8,
        uncertainty_aversion=0.3,
    )


@pytest.fixture
def depression_params() -> TransitionParameters:
    """Create depression-like transition parameters."""
    return TransitionParameters(
        reward_sensitivity=0.4,      # Anhedonia
        discount_factor=0.95,
        inverse_temperature=3.0,     # More exploitation (less exploration)
        effort_sensitivity=2.0,      # High effort aversion
        uncertainty_aversion=0.5,
    )


@pytest.fixture
def anxiety_params() -> TransitionParameters:
    """Create anxiety-like transition parameters."""
    return TransitionParameters(
        reward_sensitivity=0.9,
        discount_factor=0.95,
        inverse_temperature=2.5,     # Less exploration
        effort_sensitivity=1.0,
        uncertainty_aversion=2.0,    # High uncertainty aversion
        threat_prior=0.7,            # High threat expectation
    )


@pytest.fixture
def rng() -> np.random.Generator:
    """Create a seeded random number generator for reproducibility."""
    return np.random.default_rng(42)
