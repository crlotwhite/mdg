"""
Memorial Decision Graph - Main graph class.

This module defines the MemorialDecisionGraph class, the central
data structure for representing thought and decision processes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator
import uuid

import networkx as nx
import numpy as np

from mdg.core.nodes import ThoughtNode, LatentNode, InfluenceType, LatentParameters
from mdg.core.edges import DecisionEdge, EdgeType
from mdg.core.trajectory import Trajectory, Episode, Step
from mdg.core.parameters import TransitionParameters, LearningParameters, GraphParameters


class MemorialDecisionGraph:
    """
    Main MDG data structure.
    
    Represents human thought and decision processes as a directed graph
    where nodes represent mental states and edges represent transitions
    or choices between states.
    
    Internally uses NetworkX DiGraph for storage (composition pattern).
    Provides a high-level API for psychiatric/cognitive modeling.
    
    Attributes:
        default_params: Default parameters for the graph
    
    Example:
        >>> graph = MemorialDecisionGraph()
        >>> start = graph.add_thought(features=[0.5, 0.3, 0.7])
        >>> end = graph.add_thought(features=[0.8, 0.2, 0.4])
        >>> graph.add_edge(start, end, reward=1.0)
        >>> probs = graph.compute_transition_probs(start)
    
    ⚠️ DISCLAIMER: This is for EDUCATIONAL and RESEARCH purposes only.
    Do NOT use for clinical diagnosis or treatment.
    """
    
    def __init__(
        self,
        default_params: GraphParameters | None = None,
    ) -> None:
        """
        Initialize an empty Memorial Decision Graph.
        
        Args:
            default_params: Default parameters for transitions and learning.
                If None, uses default TransitionParameters and LearningParameters.
        """
        # Internal NetworkX graph
        self._graph: nx.DiGraph = nx.DiGraph()
        
        # Node storage (by ID)
        self._thoughts: dict[str, ThoughtNode] = {}
        self._latents: dict[str, LatentNode] = {}
        
        # Edge storage (by source_id, target_id)
        self._edges: dict[tuple[str, str], DecisionEdge] = {}
        
        # Default parameters
        self.default_params = default_params or GraphParameters()
    
    # =========================================================================
    # Node Operations
    # =========================================================================
    
    def add_thought(
        self,
        features: list[float] | np.ndarray,
        *,
        id: str | None = None,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ThoughtNode:
        """
        Add a ThoughtNode to the graph.
        
        Args:
            features: Feature vector for the node
            id: Optional custom ID (auto-generated if None)
            timestamp: Optional timestamp
            metadata: Optional metadata dictionary
        
        Returns:
            The created ThoughtNode
        
        Raises:
            ValueError: If a node with the same ID already exists
        """
        node_id = id or str(uuid.uuid4())[:8]
        
        if node_id in self._thoughts or node_id in self._latents:
            raise ValueError(f"Node with ID '{node_id}' already exists")
        
        node = ThoughtNode(
            id=node_id,
            features=features,
            timestamp=timestamp,
            metadata=metadata or {},
        )
        
        self._thoughts[node_id] = node
        self._graph.add_node(node_id, type="thought")
        
        return node
    
    def add_latent(
        self,
        influence_type: InfluenceType,
        parameters: LatentParameters | float,
        *,
        id: str | None = None,
        latent_state: list[float] | np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LatentNode:
        """
        Add a LatentNode (Ghost Node) to the graph.
        
        Args:
            influence_type: Type of influence (InfluenceType enum)
            parameters: Influence parameters (LatentParameters or float value)
            id: Optional custom ID
            latent_state: Optional latent state vector
            metadata: Optional metadata dictionary
        
        Returns:
            The created LatentNode
        """
        node_id = id or str(uuid.uuid4())[:8]
        
        if node_id in self._thoughts or node_id in self._latents:
            raise ValueError(f"Node with ID '{node_id}' already exists")
        
        # Convert float to LatentParameters if needed
        if isinstance(parameters, (int, float)):
            parameters = LatentParameters(value=float(parameters))
        
        node = LatentNode(
            id=node_id,
            influence_type=influence_type,
            parameters=parameters,
            latent_state=latent_state,
            metadata=metadata or {},
        )
        
        self._latents[node_id] = node
        self._graph.add_node(node_id, type="latent")
        
        return node
    
    def get_node(self, node_id: str) -> ThoughtNode | LatentNode | None:
        """
        Get a node by ID.
        
        Args:
            node_id: The node ID
        
        Returns:
            The node, or None if not found
        """
        if node_id in self._thoughts:
            return self._thoughts[node_id]
        if node_id in self._latents:
            return self._latents[node_id]
        return None
    
    def get_thought(self, node_id: str) -> ThoughtNode | None:
        """Get a ThoughtNode by ID."""
        return self._thoughts.get(node_id)
    
    def get_latent(self, node_id: str) -> LatentNode | None:
        """Get a LatentNode by ID."""
        return self._latents.get(node_id)
    
    def get_thoughts(self) -> list[ThoughtNode]:
        """Get all ThoughtNodes in the graph."""
        return list(self._thoughts.values())
    
    def get_latents(self) -> list[LatentNode]:
        """Get all LatentNodes in the graph."""
        return list(self._latents.values())
    
    @property
    def n_thoughts(self) -> int:
        """Number of ThoughtNodes in the graph."""
        return len(self._thoughts)
    
    @property
    def n_latents(self) -> int:
        """Number of LatentNodes in the graph."""
        return len(self._latents)
    
    @property
    def n_nodes(self) -> int:
        """Total number of nodes in the graph."""
        return self.n_thoughts + self.n_latents
    
    @property
    def n_edges(self) -> int:
        """Number of edges in the graph."""
        return len(self._edges)
    
    def remove_node(self, node_id: str) -> bool:
        """
        Remove a node and all connected edges.
        
        Args:
            node_id: ID of the node to remove
        
        Returns:
            True if node was removed, False if not found
        """
        if node_id not in self._thoughts and node_id not in self._latents:
            return False
        
        # Remove from storage
        self._thoughts.pop(node_id, None)
        self._latents.pop(node_id, None)
        
        # Remove connected edges
        edges_to_remove = [
            key for key in self._edges
            if key[0] == node_id or key[1] == node_id
        ]
        for key in edges_to_remove:
            del self._edges[key]
        
        # Remove from NetworkX graph
        self._graph.remove_node(node_id)
        
        return True
    
    # =========================================================================
    # Edge Operations
    # =========================================================================
    
    def add_edge(
        self,
        source: str | ThoughtNode,
        target: str | ThoughtNode,
        *,
        reward: float = 0.0,
        cost: float = 0.0,
        uncertainty: float = 0.0,
        probability: float | None = None,
        edge_type: EdgeType = EdgeType.ACTION,
        metadata: dict[str, Any] | None = None,
    ) -> DecisionEdge:
        """
        Add a DecisionEdge between nodes.
        
        Args:
            source: Source node or node ID
            target: Target node or node ID
            reward: Immediate reward for this transition
            cost: Cost of transition
            uncertainty: Uncertainty level
            probability: Fixed probability (None for dynamic computation)
            edge_type: Type of edge
            metadata: Additional metadata
        
        Returns:
            The created DecisionEdge
        
        Raises:
            ValueError: If source or target node doesn't exist
        """
        source_id = source.id if isinstance(source, ThoughtNode) else source
        target_id = target.id if isinstance(target, ThoughtNode) else target
        
        # Validate nodes exist
        if source_id not in self._thoughts and source_id not in self._latents:
            raise ValueError(f"Source node '{source_id}' not found")
        if target_id not in self._thoughts and target_id not in self._latents:
            raise ValueError(f"Target node '{target_id}' not found")
        
        edge = DecisionEdge(
            source_id=source_id,
            target_id=target_id,
            reward=reward,
            cost=cost,
            uncertainty=uncertainty,
            probability=probability,
            edge_type=edge_type,
            metadata=metadata or {},
        )
        
        self._edges[(source_id, target_id)] = edge
        self._graph.add_edge(source_id, target_id)
        
        return edge
    
    def get_edge(self, source_id: str, target_id: str) -> DecisionEdge | None:
        """Get edge between two nodes."""
        return self._edges.get((source_id, target_id))
    
    def get_outgoing(self, node_id: str) -> list[DecisionEdge]:
        """Get all outgoing edges from a node."""
        return [
            edge for key, edge in self._edges.items()
            if key[0] == node_id
        ]
    
    def get_incoming(self, node_id: str) -> list[DecisionEdge]:
        """Get all incoming edges to a node."""
        return [
            edge for key, edge in self._edges.items()
            if key[1] == node_id
        ]
    
    def get_neighbors(self, node_id: str) -> list[str]:
        """Get IDs of nodes reachable from the given node."""
        return [edge.target_id for edge in self.get_outgoing(node_id)]
    
    def remove_edge(self, source_id: str, target_id: str) -> bool:
        """
        Remove an edge.
        
        Returns:
            True if edge was removed, False if not found
        """
        key = (source_id, target_id)
        if key not in self._edges:
            return False
        
        del self._edges[key]
        self._graph.remove_edge(source_id, target_id)
        return True
    
    # =========================================================================
    # Value Computation
    # =========================================================================
    
    def compute_q_values(
        self,
        node: str | ThoughtNode,
        params: TransitionParameters | None = None,
    ) -> dict[str, float]:
        """
        Compute Q-values for all outgoing edges from a node.
        
        Args:
            node: Node or node ID
            params: Transition parameters (uses default if None)
        
        Returns:
            Dictionary mapping target_id to Q-value
        """
        node_id = node.id if isinstance(node, ThoughtNode) else node
        params = params or self.default_params.transition
        
        q_values: dict[str, float] = {}
        
        for edge in self.get_outgoing(node_id):
            target = self.get_thought(edge.target_id)
            target_value = target.value if target else 0.0
            
            q = edge.compute_q_value(target_value, params)
            q_values[edge.target_id] = q
            edge.set_q_value(q)
        
        return q_values
    
    def compute_transition_probs(
        self,
        node: str | ThoughtNode,
        params: TransitionParameters | None = None,
    ) -> dict[str, float]:
        """
        Compute transition probabilities using softmax over Q-values.
        
        Args:
            node: Node or node ID
            params: Transition parameters (uses default if None)
        
        Returns:
            Dictionary mapping target_id to probability
        """
        params = params or self.default_params.transition
        q_values = self.compute_q_values(node, params)
        
        if not q_values:
            return {}
        
        # Softmax with inverse temperature (β)
        beta = params.inverse_temperature
        q_array = np.array(list(q_values.values()))
        
        # Numerical stability: subtract max
        q_array = q_array - np.max(q_array)
        exp_q = np.exp(beta * q_array)
        probs = exp_q / np.sum(exp_q)
        
        return dict(zip(q_values.keys(), probs.tolist()))
    
    def get_value(self, node: str | ThoughtNode) -> float:
        """
        Get estimated value of a node.
        
        For ThoughtNodes, returns the stored value.
        For LatentNodes, returns 0.0.
        
        Args:
            node: Node or node ID
        
        Returns:
            Node value
        """
        node_id = node.id if hasattr(node, 'id') else node
        thought = self.get_thought(node_id)
        return thought.value if thought else 0.0
    
    def set_value(self, node: str | ThoughtNode, value: float) -> None:
        """Set the value of a ThoughtNode."""
        node_id = node.id if hasattr(node, 'id') else node
        thought = self.get_thought(node_id)
        if thought:
            thought.set_value(value)
    
    # =========================================================================
    # Simulation
    # =========================================================================
    
    def sample_transition(
        self,
        node: str | ThoughtNode,
        params: TransitionParameters | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[ThoughtNode | None, DecisionEdge | None, float]:
        """
        Sample next state based on transition probabilities.
        
        Args:
            node: Current node or node ID
            params: Transition parameters
            rng: Random number generator (uses default if None)
        
        Returns:
            Tuple of (next_node, edge, reward) or (None, None, 0.0) if no transitions
        """
        rng = rng or np.random.default_rng()
        probs = self.compute_transition_probs(node, params)
        
        if not probs:
            return None, None, 0.0
        
        # Sample from probability distribution
        target_ids = list(probs.keys())
        prob_values = list(probs.values())
        
        chosen_idx = rng.choice(len(target_ids), p=prob_values)
        chosen_target = target_ids[chosen_idx]
        
        node_id = node.id if hasattr(node, 'id') else node
        edge = self.get_edge(node_id, chosen_target)
        next_node = self.get_thought(chosen_target)
        reward = edge.reward if edge else 0.0
        
        return next_node, edge, reward
    
    def simulate_episode(
        self,
        start: str | ThoughtNode,
        max_steps: int = 100,
        terminal_nodes: set[str] | None = None,
        terminal_condition: Callable[[ThoughtNode], bool] | None = None,
        params: TransitionParameters | None = None,
        rng: np.random.Generator | None = None,
    ) -> Episode:
        """
        Simulate a full episode from a start node.
        
        Args:
            start: Starting node or node ID
            max_steps: Maximum number of steps
            terminal_nodes: Set of node IDs that end the episode
            terminal_condition: Function that returns True for terminal nodes
            params: Transition parameters
            rng: Random number generator
        
        Returns:
            Episode containing the trajectory
        """
        rng = rng or np.random.default_rng()
        start_id = start.id if hasattr(start, 'id') else start
        
        episode = Episode(start_node_id=start_id)
        
        current_node = self.get_thought(start_id)
        if current_node is None:
            raise ValueError(f"Start node '{start_id}' not found or not a ThoughtNode")
        
        # Add initial step
        episode.append(current_node.id, reward=0.0, timestamp=0.0)
        
        for step in range(max_steps):
            # Check terminal conditions
            if terminal_nodes and current_node.id in terminal_nodes:
                episode.set_terminal(current_node.id, outcome="terminal_node")
                break
            
            if terminal_condition and terminal_condition(current_node):
                episode.set_terminal(current_node.id, outcome="terminal_condition")
                break
            
            # Sample next transition
            next_node, edge, reward = self.sample_transition(
                current_node, params, rng
            )
            
            if next_node is None:
                episode.set_terminal(current_node.id, outcome="no_transitions")
                break
            
            # Record step
            episode.append(
                next_node.id,
                reward=reward,
                edge_id=(current_node.id, next_node.id),
                timestamp=float(step + 1),
            )
            
            current_node = next_node
        else:
            # Max steps reached
            episode.set_terminal(current_node.id, outcome="timeout")
        
        return episode
    
    # =========================================================================
    # Learning
    # =========================================================================
    
    def update_from_transition(
        self,
        source: str | ThoughtNode,
        target: str | ThoughtNode,
        reward: float,
        params: LearningParameters | None = None,
    ) -> float:
        """
        Update Q-values from an observed transition.
        
        Uses Q-learning update with asymmetric learning rates:
            Q(s,a) ← Q(s,a) + α · δ
        where δ = r + γ·max(Q(s')) - Q(s,a)
        
        Args:
            source: Source node or ID
            target: Target node or ID
            reward: Observed reward
            params: Learning parameters
        
        Returns:
            Prediction error (δ)
        """
        params = params or self.default_params.learning
        trans_params = self.default_params.transition
        
        source_id = source.id if hasattr(source, 'id') else source
        target_id = target.id if hasattr(target, 'id') else target
        
        edge = self.get_edge(source_id, target_id)
        if edge is None:
            raise ValueError(f"Edge from '{source_id}' to '{target_id}' not found")
        
        target_node = self.get_thought(target_id)
        
        # Current Q-value
        current_q = edge.q_value
        
        # Max Q-value from next state
        if target_node:
            next_q_values = self.compute_q_values(target_node, trans_params)
            max_next_q = max(next_q_values.values()) if next_q_values else 0.0
        else:
            max_next_q = 0.0
        
        # Prediction error
        gamma = trans_params.discount_factor
        delta = reward + gamma * max_next_q - current_q
        
        # Asymmetric learning rate
        alpha = params.get_learning_rate(delta)
        
        # Update Q-value
        new_q = current_q + alpha * delta
        edge.set_q_value(new_q)
        
        return delta
    
    def update_from_trajectory(
        self,
        trajectory: Trajectory,
        params: LearningParameters | None = None,
    ) -> list[float]:
        """
        Update Q-values from a full trajectory.
        
        Args:
            trajectory: Trajectory to learn from
            params: Learning parameters
        
        Returns:
            List of prediction errors
        """
        errors = []
        
        for i in range(len(trajectory) - 1):
            step = trajectory[i]
            next_step = trajectory[i + 1]
            
            if step.edge_id:
                source_id, target_id = step.edge_id
            else:
                source_id = step.node_id
                target_id = next_step.node_id
            
            delta = self.update_from_transition(
                source_id, target_id, next_step.reward, params
            )
            errors.append(delta)
        
        return errors
    
    # =========================================================================
    # Analysis
    # =========================================================================
    
    def to_adjacency_matrix(
        self,
        weight: str = "probability",
        node_order: list[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Export transition probabilities or Q-values as adjacency matrix.
        
        Args:
            weight: "probability", "q_value", "reward", or "cost"
            node_order: Optional ordering of nodes
        
        Returns:
            Tuple of (matrix, node_ids)
        """
        thought_ids = node_order or list(self._thoughts.keys())
        n = len(thought_ids)
        id_to_idx = {id_: i for i, id_ in enumerate(thought_ids)}
        
        matrix = np.zeros((n, n))
        
        for (src, tgt), edge in self._edges.items():
            if src in id_to_idx and tgt in id_to_idx:
                i, j = id_to_idx[src], id_to_idx[tgt]
                
                if weight == "probability":
                    # Compute probabilities
                    probs = self.compute_transition_probs(src)
                    matrix[i, j] = probs.get(tgt, 0.0)
                elif weight == "q_value":
                    matrix[i, j] = edge.q_value
                elif weight == "reward":
                    matrix[i, j] = edge.reward
                elif weight == "cost":
                    matrix[i, j] = edge.cost
        
        return matrix, thought_ids
    
    def to_networkx(self) -> nx.DiGraph:
        """
        Export to NetworkX DiGraph with all attributes.
        
        Returns:
            NetworkX DiGraph
        """
        G = nx.DiGraph()
        
        # Add thought nodes
        for node_id, node in self._thoughts.items():
            G.add_node(
                node_id,
                type="thought",
                features=node.features.tolist(),
                value=node.value,
                timestamp=node.timestamp,
                metadata=node.metadata,
            )
        
        # Add latent nodes
        for node_id, node in self._latents.items():
            G.add_node(
                node_id,
                type="latent",
                influence_type=node.influence_type.value,
                parameter_value=node.parameters.value,
                metadata=node.metadata,
            )
        
        # Add edges
        for (src, tgt), edge in self._edges.items():
            G.add_edge(
                src, tgt,
                reward=edge.reward,
                cost=edge.cost,
                uncertainty=edge.uncertainty,
                probability=edge.probability,
                q_value=edge.q_value,
                edge_type=edge.edge_type.value,
                metadata=edge.metadata,
            )
        
        return G
    
    # =========================================================================
    # Serialization
    # =========================================================================
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize graph to dictionary."""
        return {
            "thoughts": {id_: node.to_dict() for id_, node in self._thoughts.items()},
            "latents": {id_: node.to_dict() for id_, node in self._latents.items()},
            "edges": [edge.to_dict() for edge in self._edges.values()],
            "default_params": self.default_params.to_dict(),
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemorialDecisionGraph:
        """Deserialize graph from dictionary."""
        params = GraphParameters.from_dict(data.get("default_params", {}))
        graph = cls(default_params=params)
        
        # Add thoughts
        for id_, node_data in data.get("thoughts", {}).items():
            node = ThoughtNode.from_dict(node_data)
            graph._thoughts[id_] = node
            graph._graph.add_node(id_, type="thought")
        
        # Add latents
        for id_, node_data in data.get("latents", {}).items():
            node = LatentNode.from_dict(node_data)
            graph._latents[id_] = node
            graph._graph.add_node(id_, type="latent")
        
        # Add edges
        for edge_data in data.get("edges", []):
            edge = DecisionEdge.from_dict(edge_data)
            graph._edges[(edge.source_id, edge.target_id)] = edge
            graph._graph.add_edge(edge.source_id, edge.target_id)
        
        return graph
    
    def save(self, path: str | Path) -> None:
        """
        Save graph to file.
        
        Args:
            path: File path (extension determines format: .json or .pkl)
        """
        path = Path(path)
        data = self.to_dict()
        
        if path.suffix == ".json":
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        else:
            import pickle
            with open(path, "wb") as f:
                pickle.dump(data, f)
    
    @classmethod
    def load(cls, path: str | Path) -> MemorialDecisionGraph:
        """
        Load graph from file.
        
        Args:
            path: File path
        
        Returns:
            Loaded graph
        """
        path = Path(path)
        
        if path.suffix == ".json":
            with open(path, "r") as f:
                data = json.load(f)
        else:
            import pickle
            with open(path, "rb") as f:
                data = pickle.load(f)
        
        return cls.from_dict(data)
    
    # =========================================================================
    # Dunder Methods
    # =========================================================================
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"MemorialDecisionGraph("
            f"thoughts={self.n_thoughts}, "
            f"latents={self.n_latents}, "
            f"edges={self.n_edges})"
        )
    
    def __len__(self) -> int:
        """Return total number of nodes."""
        return self.n_nodes
    
    def __contains__(self, node_id: str) -> bool:
        """Check if a node ID exists in the graph."""
        return node_id in self._thoughts or node_id in self._latents
    
    def __iter__(self) -> Iterator[str]:
        """Iterate over all node IDs."""
        yield from self._thoughts.keys()
        yield from self._latents.keys()
