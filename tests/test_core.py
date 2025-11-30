"""
Tests for MDG core data structures.
"""

import pytest
import numpy as np

from mdg.core.nodes import ThoughtNode, LatentNode, InfluenceType, LatentParameters
from mdg.core.edges import DecisionEdge, EdgeType
from mdg.core.graph import MemorialDecisionGraph
from mdg.core.trajectory import Trajectory, Episode, Step
from mdg.core.parameters import TransitionParameters, LearningParameters, GraphParameters


class TestThoughtNode:
    """Tests for ThoughtNode class."""
    
    def test_create_with_features(self):
        """Test basic node creation."""
        node = ThoughtNode(features=[0.5, 0.3, 0.7])
        
        assert node.n_features == 3
        assert np.allclose(node.features, [0.5, 0.3, 0.7])
        assert node.timestamp is None
        assert node.metadata == {}
    
    def test_create_with_all_params(self):
        """Test node creation with all parameters."""
        node = ThoughtNode(
            id="test_node",
            features=[1.0, 2.0],
            timestamp=10.5,
            metadata={"description": "Test node"},
        )
        
        assert node.id == "test_node"
        assert node.timestamp == 10.5
        assert node.metadata["description"] == "Test node"
    
    def test_features_immutable(self):
        """Test that features array is immutable."""
        node = ThoughtNode(features=[0.5, 0.3])
        
        with pytest.raises(ValueError):
            node.features[0] = 999.0
    
    def test_distance_euclidean(self):
        """Test Euclidean distance computation."""
        node1 = ThoughtNode(features=[0.0, 0.0])
        node2 = ThoughtNode(features=[3.0, 4.0])
        
        assert node1.distance(node2) == 5.0
        assert node1.distance(node2, metric="euclidean") == 5.0
    
    def test_distance_manhattan(self):
        """Test Manhattan distance computation."""
        node1 = ThoughtNode(features=[0.0, 0.0])
        node2 = ThoughtNode(features=[3.0, 4.0])
        
        assert node1.distance(node2, metric="manhattan") == 7.0
    
    def test_distance_cosine(self):
        """Test cosine distance computation."""
        node1 = ThoughtNode(features=[1.0, 0.0])
        node2 = ThoughtNode(features=[0.0, 1.0])
        
        # Orthogonal vectors have cosine similarity 0, distance 1
        assert np.isclose(node1.distance(node2, metric="cosine"), 1.0)
    
    def test_serialization(self):
        """Test to_dict and from_dict."""
        node = ThoughtNode(
            id="test",
            features=[0.5, 0.3],
            timestamp=1.0,
            metadata={"key": "value"},
        )
        node.set_value(5.0)
        
        data = node.to_dict()
        restored = ThoughtNode.from_dict(data)
        
        assert restored.id == node.id
        assert np.allclose(restored.features, node.features)
        assert restored.timestamp == node.timestamp
        assert restored.metadata == node.metadata
        assert restored.value == node.value
    
    def test_value_property(self):
        """Test value getter and setter."""
        node = ThoughtNode(features=[0.5])
        
        assert node.value == 0.0
        node.set_value(10.0)
        assert node.value == 10.0


class TestLatentNode:
    """Tests for LatentNode class."""
    
    def test_create_basic(self):
        """Test basic latent node creation."""
        node = LatentNode(
            influence_type=InfluenceType.REWARD_BIAS,
            parameters=LatentParameters(value=0.5),
        )
        
        assert node.influence_type == InfluenceType.REWARD_BIAS
        assert node.value == 0.5
    
    def test_apply_influence_reward_bias(self):
        """Test reward bias influence."""
        node = LatentNode(
            influence_type=InfluenceType.REWARD_BIAS,
            parameters=LatentParameters(value=0.5),
        )
        
        # Should multiply input by 0.5
        assert node.apply_influence(10.0) == 5.0
    
    def test_apply_influence_temporal_discount(self):
        """Test temporal discounting influence."""
        node = LatentNode(
            influence_type=InfluenceType.TEMPORAL_DISCOUNT,
            parameters=LatentParameters(value=0.1),  # k = 0.1
        )
        
        # V = A / (1 + k*D) = 10 / (1 + 0.1*5) = 10 / 1.5 ≈ 6.67
        result = node.apply_influence(10.0, context={"delay": 5.0})
        assert np.isclose(result, 10.0 / 1.5)
    
    def test_apply_influence_effort_sensitivity(self):
        """Test effort sensitivity influence."""
        node = LatentNode(
            influence_type=InfluenceType.EFFORT_SENSITIVITY,
            parameters=LatentParameters(value=2.0),  # s = 2.0
        )
        
        # V = R / (E+1)^s = 10 / (2+1)^2 = 10 / 9 ≈ 1.11
        result = node.apply_influence(10.0, context={"effort": 2.0})
        assert np.isclose(result, 10.0 / 9.0)
    
    def test_serialization(self):
        """Test serialization."""
        node = LatentNode(
            id="test_latent",
            influence_type=InfluenceType.THREAT_PRIOR,
            parameters=LatentParameters(value=0.7, bounds=(0, 1)),
            metadata={"description": "High threat prior"},
        )
        
        data = node.to_dict()
        restored = LatentNode.from_dict(data)
        
        assert restored.id == node.id
        assert restored.influence_type == node.influence_type
        assert restored.value == node.value


class TestLatentParameters:
    """Tests for LatentParameters class."""
    
    def test_bounds_validation(self):
        """Test that bounds are validated."""
        with pytest.raises(ValueError):
            LatentParameters(value=1.5, bounds=(0, 1))
    
    def test_clip(self):
        """Test clipping function."""
        params = LatentParameters(value=0.5, bounds=(0, 1))
        
        clipped = params.clip(1.5)
        assert clipped.value == 1.0
        
        clipped = params.clip(-0.5)
        assert clipped.value == 0.0


class TestDecisionEdge:
    """Tests for DecisionEdge class."""
    
    def test_create_basic(self):
        """Test basic edge creation."""
        edge = DecisionEdge(
            source_id="node_1",
            target_id="node_2",
            reward=5.0,
            cost=2.0,
        )
        
        assert edge.source_id == "node_1"
        assert edge.target_id == "node_2"
        assert edge.net_value == 3.0
    
    def test_key_property(self):
        """Test key property."""
        edge = DecisionEdge("a", "b")
        assert edge.key == ("a", "b")
    
    def test_compute_q_value(self):
        """Test Q-value computation."""
        edge = DecisionEdge(
            source_id="a",
            target_id="b",
            reward=10.0,
            cost=2.0,
            uncertainty=1.0,
        )
        
        params = TransitionParameters(
            reward_sensitivity=0.8,
            effort_sensitivity=1.0,
            uncertainty_aversion=0.5,
            discount_factor=0.9,
        )
        
        target_value = 5.0
        q = edge.compute_q_value(target_value, params)
        
        # Q = 0.8*10 - 1.0*2 - 0.5*1 + 0.9*5 = 8 - 2 - 0.5 + 4.5 = 10.0
        assert np.isclose(q, 10.0)
    
    def test_probability_validation(self):
        """Test probability bounds validation."""
        with pytest.raises(ValueError):
            DecisionEdge("a", "b", probability=1.5)
    
    def test_serialization(self):
        """Test serialization."""
        edge = DecisionEdge(
            source_id="a",
            target_id="b",
            reward=5.0,
            cost=1.0,
            edge_type=EdgeType.ACTION,
            metadata={"action": "do_something"},
        )
        edge.set_q_value(7.5)
        
        data = edge.to_dict()
        restored = DecisionEdge.from_dict(data)
        
        assert restored.source_id == edge.source_id
        assert restored.target_id == edge.target_id
        assert restored.reward == edge.reward
        assert restored.q_value == edge.q_value


class TestTransitionParameters:
    """Tests for TransitionParameters class."""
    
    def test_default_values(self):
        """Test default parameter values."""
        params = TransitionParameters()
        
        assert params.reward_sensitivity == 1.0
        assert params.discount_factor == 0.99
        assert params.inverse_temperature == 1.0
    
    def test_with_updates(self):
        """Test with_updates method."""
        params = TransitionParameters()
        updated = params.with_updates(reward_sensitivity=0.5, effort_sensitivity=2.0)
        
        assert params.reward_sensitivity == 1.0  # Original unchanged
        assert updated.reward_sensitivity == 0.5
        assert updated.effort_sensitivity == 2.0
    
    def test_validation(self):
        """Test parameter validation."""
        with pytest.raises(ValueError):
            TransitionParameters(discount_factor=1.5)


class TestLearningParameters:
    """Tests for LearningParameters class."""
    
    def test_get_learning_rate_asymmetric(self):
        """Test asymmetric learning rate selection."""
        params = LearningParameters(
            learning_rate_positive=0.1,
            learning_rate_negative=0.3,
        )
        
        assert params.get_learning_rate(1.0) == 0.1   # Positive PE
        assert params.get_learning_rate(-1.0) == 0.3  # Negative PE
        assert params.get_learning_rate(0.0) == 0.1   # Zero is positive


class TestMemorialDecisionGraph:
    """Tests for MemorialDecisionGraph class."""
    
    def test_create_empty_graph(self):
        """Test creating an empty graph."""
        graph = MemorialDecisionGraph()
        
        assert graph.n_thoughts == 0
        assert graph.n_latents == 0
        assert graph.n_edges == 0
    
    def test_add_thought(self):
        """Test adding thought nodes."""
        graph = MemorialDecisionGraph()
        
        node = graph.add_thought(features=[0.5, 0.3, 0.7])
        
        assert graph.n_thoughts == 1
        assert graph.get_thought(node.id) is node
        assert node.id in graph
    
    def test_add_latent(self):
        """Test adding latent nodes."""
        graph = MemorialDecisionGraph()
        
        node = graph.add_latent(
            influence_type=InfluenceType.REWARD_BIAS,
            parameters=0.5,
        )
        
        assert graph.n_latents == 1
        assert graph.get_latent(node.id) is node
    
    def test_add_edge(self):
        """Test adding edges."""
        graph = MemorialDecisionGraph()
        
        n1 = graph.add_thought(features=[0.5])
        n2 = graph.add_thought(features=[0.7])
        
        edge = graph.add_edge(n1, n2, reward=5.0)
        
        assert graph.n_edges == 1
        assert graph.get_edge(n1.id, n2.id) is edge
        assert n2.id in graph.get_neighbors(n1.id)
    
    def test_compute_transition_probs(self):
        """Test transition probability computation."""
        graph = MemorialDecisionGraph()
        
        start = graph.add_thought(features=[0.5])
        end1 = graph.add_thought(features=[0.7])
        end2 = graph.add_thought(features=[0.3])
        
        # Equal rewards should give roughly equal probabilities
        graph.add_edge(start, end1, reward=1.0)
        graph.add_edge(start, end2, reward=1.0)
        
        probs = graph.compute_transition_probs(start)
        
        assert len(probs) == 2
        assert np.isclose(sum(probs.values()), 1.0)
    
    def test_compute_transition_probs_with_inverse_temp(self):
        """Test that inverse temperature affects choice determinism."""
        graph = MemorialDecisionGraph()
        
        start = graph.add_thought(features=[0.5])
        end1 = graph.add_thought(features=[0.7])
        end2 = graph.add_thought(features=[0.3])
        
        graph.add_edge(start, end1, reward=10.0)  # Much higher reward
        graph.add_edge(start, end2, reward=1.0)
        
        # High inverse temperature → more deterministic
        high_beta = TransitionParameters(inverse_temperature=10.0)
        probs_deterministic = graph.compute_transition_probs(start, high_beta)
        
        # Low inverse temperature → more random
        low_beta = TransitionParameters(inverse_temperature=0.1)
        probs_random = graph.compute_transition_probs(start, low_beta)
        
        # High β should concentrate probability on better option
        assert probs_deterministic[end1.id] > probs_random[end1.id]
    
    def test_sample_transition(self):
        """Test transition sampling."""
        graph = MemorialDecisionGraph()
        
        start = graph.add_thought(features=[0.5])
        end = graph.add_thought(features=[0.7])
        
        graph.add_edge(start, end, reward=1.0)
        
        next_node, edge, reward = graph.sample_transition(start)
        
        assert next_node is end
        assert edge is not None
        assert reward == 1.0
    
    def test_simulate_episode(self):
        """Test episode simulation."""
        graph = MemorialDecisionGraph()
        
        n1 = graph.add_thought(id="start", features=[0.5])
        n2 = graph.add_thought(id="middle", features=[0.7])
        n3 = graph.add_thought(id="end", features=[0.9])
        
        graph.add_edge(n1, n2, reward=1.0)
        graph.add_edge(n2, n3, reward=2.0)
        
        episode = graph.simulate_episode(
            start=n1,
            terminal_nodes={"end"},
            max_steps=10,
        )
        
        assert episode.is_complete
        assert episode.start_node_id == "start"
        assert episode.terminal_node_id == "end"
        assert len(episode) == 3
    
    def test_update_from_transition(self):
        """Test Q-learning update."""
        graph = MemorialDecisionGraph()
        
        n1 = graph.add_thought(features=[0.5])
        n2 = graph.add_thought(features=[0.7])
        
        edge = graph.add_edge(n1, n2, reward=0.0)
        
        # Initial Q should be 0
        assert edge.q_value == 0.0
        
        # Update with positive reward
        delta = graph.update_from_transition(n1, n2, reward=10.0)
        
        # Prediction error should be positive
        assert delta > 0
        # Q-value should have increased
        assert edge.q_value > 0
    
    def test_serialization(self):
        """Test graph serialization."""
        graph = MemorialDecisionGraph()
        
        n1 = graph.add_thought(id="n1", features=[0.5])
        n2 = graph.add_thought(id="n2", features=[0.7])
        graph.add_latent(
            id="l1",
            influence_type=InfluenceType.REWARD_BIAS,
            parameters=0.5,
        )
        graph.add_edge(n1, n2, reward=5.0)
        
        data = graph.to_dict()
        restored = MemorialDecisionGraph.from_dict(data)
        
        assert restored.n_thoughts == 2
        assert restored.n_latents == 1
        assert restored.n_edges == 1
        assert "n1" in restored
        assert "l1" in restored
    
    def test_to_networkx(self):
        """Test NetworkX export."""
        graph = MemorialDecisionGraph()
        
        n1 = graph.add_thought(features=[0.5])
        n2 = graph.add_thought(features=[0.7])
        graph.add_edge(n1, n2, reward=5.0)
        
        G = graph.to_networkx()
        
        assert len(G.nodes) == 2
        assert len(G.edges) == 1
        assert G.nodes[n1.id]["type"] == "thought"


class TestTrajectory:
    """Tests for Trajectory class."""
    
    def test_create_and_append(self):
        """Test trajectory creation and appending."""
        traj = Trajectory()
        
        traj.append("n1", reward=0.0)
        traj.append("n2", reward=1.0, edge_id=("n1", "n2"))
        traj.append("n3", reward=2.0, edge_id=("n2", "n3"))
        
        assert len(traj) == 3
        assert traj.total_reward == 3.0
    
    def test_node_sequence(self):
        """Test node sequence extraction."""
        traj = Trajectory()
        traj.append("a")
        traj.append("b")
        traj.append("c")
        
        assert traj.node_sequence == ["a", "b", "c"]
    
    def test_revisitation_rate(self):
        """Test revisitation rate computation."""
        traj = Trajectory()
        traj.append("a")
        traj.append("b")
        traj.append("a")  # Revisit
        traj.append("c")
        
        rate = traj.get_revisitation_rate()
        assert rate == 0.25  # 1 revisit out of 4 steps
    
    def test_detect_loops(self):
        """Test loop detection."""
        traj = Trajectory()
        for node_id in ["a", "b", "c", "a", "b", "c"]:
            traj.append(node_id)
        
        loops = traj.detect_loops(min_length=2)
        assert ["a", "b", "c"] in loops
    
    def test_diversity(self):
        """Test diversity entropy computation."""
        # All same node → entropy = 0
        traj_uniform = Trajectory()
        for _ in range(5):
            traj_uniform.append("a")
        assert traj_uniform.compute_diversity() == 0.0
        
        # Different nodes → entropy > 0
        traj_diverse = Trajectory()
        for node_id in ["a", "b", "c", "d"]:
            traj_diverse.append(node_id)
        assert traj_diverse.compute_diversity() > 0.0
    
    def test_serialization(self):
        """Test trajectory serialization."""
        traj = Trajectory()
        traj.append("n1", reward=1.0)
        traj.append("n2", reward=2.0)
        
        data = traj.to_dict()
        restored = Trajectory.from_dict(data)
        
        assert len(restored) == 2
        assert restored.total_reward == 3.0


class TestEpisode:
    """Tests for Episode class."""
    
    def test_episode_completion(self):
        """Test episode completion tracking."""
        episode = Episode(start_node_id="start")
        
        assert not episode.is_complete
        
        episode.append("start")
        episode.append("end")
        episode.set_terminal("end", outcome="success")
        
        assert episode.is_complete
        assert episode.outcome == "success"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
