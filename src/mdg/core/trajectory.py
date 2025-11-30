"""
Trajectory classes for the Memorial Decision Graph.

This module defines:
- Step: A single step in a trajectory
- Trajectory: Ordered sequence of visited states
- Episode: Complete episode with start and terminal states
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterator
import math

import numpy as np

if TYPE_CHECKING:
    from mdg.core.graph import MemorialDecisionGraph


@dataclass
class Step:
    """
    A single step in a trajectory.
    
    Represents one transition in the agent's experience, capturing
    the node visited, reward received, and associated metadata.
    
    Attributes:
        node_id: ID of the node visited at this step
        timestamp: Time of this step
        reward: Reward received at this step
        edge_id: Optional (source_id, target_id) tuple of the edge taken
        metadata: Additional step-specific information
    """
    
    node_id: str
    timestamp: float
    reward: float = 0.0
    edge_id: tuple[str, str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "node_id": self.node_id,
            "timestamp": self.timestamp,
            "reward": self.reward,
            "edge_id": self.edge_id,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        """Deserialize from dictionary."""
        edge_id = data.get("edge_id")
        if edge_id is not None:
            edge_id = tuple(edge_id)
        return cls(
            node_id=data["node_id"],
            timestamp=data["timestamp"],
            reward=data.get("reward", 0.0),
            edge_id=edge_id,
            metadata=data.get("metadata", {}),
        )


class Trajectory:
    """
    Ordered sequence of visited states.
    
    Represents a single episode or segment of experience. Trajectories
    are first-class objects that can be analyzed, replayed, and used
    for learning updates.
    
    Attributes:
        steps: List of Step objects
    
    Example:
        >>> traj = Trajectory()
        >>> traj.append("node_1", reward=0.0)
        >>> traj.append("node_2", reward=1.0, edge_id=("node_1", "node_2"))
        >>> traj.total_reward
        1.0
        >>> len(traj)
        2
    """
    
    def __init__(self, steps: list[Step] | None = None) -> None:
        """
        Initialize a trajectory.
        
        Args:
            steps: Optional initial list of steps
        """
        self.steps: list[Step] = steps or []
        self._start_time: float = 0.0
    
    def __len__(self) -> int:
        """Return number of steps in the trajectory."""
        return len(self.steps)
    
    def __iter__(self) -> Iterator[Step]:
        """Iterate over steps."""
        return iter(self.steps)
    
    def __getitem__(self, idx: int) -> Step:
        """Get step by index."""
        return self.steps[idx]
    
    def __repr__(self) -> str:
        """String representation."""
        return f"Trajectory(steps={len(self.steps)}, total_reward={self.total_reward:.2f})"
    
    def append(
        self,
        node_id: str,
        reward: float = 0.0,
        edge_id: tuple[str, str] | None = None,
        timestamp: float | None = None,
        **metadata: Any,
    ) -> None:
        """
        Add a step to the trajectory.
        
        Args:
            node_id: ID of the node visited
            reward: Reward received (default 0.0)
            edge_id: Optional (source, target) tuple
            timestamp: Optional timestamp (auto-incremented if None)
            **metadata: Additional metadata
        """
        if timestamp is None:
            if self.steps:
                timestamp = self.steps[-1].timestamp + 1.0
            else:
                timestamp = self._start_time
        
        step = Step(
            node_id=node_id,
            timestamp=timestamp,
            reward=reward,
            edge_id=edge_id,
            metadata=metadata,
        )
        self.steps.append(step)
    
    @property
    def total_reward(self) -> float:
        """Sum of all rewards in the trajectory."""
        return sum(step.reward for step in self.steps)
    
    @property
    def node_sequence(self) -> list[str]:
        """List of visited node IDs in order."""
        return [step.node_id for step in self.steps]
    
    @property
    def duration(self) -> float:
        """Time from first to last step."""
        if len(self.steps) < 2:
            return 0.0
        return self.steps[-1].timestamp - self.steps[0].timestamp
    
    @property
    def first_node_id(self) -> str | None:
        """ID of the first node, or None if empty."""
        return self.steps[0].node_id if self.steps else None
    
    @property
    def last_node_id(self) -> str | None:
        """ID of the last node, or None if empty."""
        return self.steps[-1].node_id if self.steps else None
    
    def get_revisits(self) -> dict[str, int]:
        """
        Count visits per node.
        
        Returns:
            Dictionary mapping node_id to visit count
        """
        counts: dict[str, int] = {}
        for step in self.steps:
            counts[step.node_id] = counts.get(step.node_id, 0) + 1
        return counts
    
    def get_revisitation_rate(self) -> float:
        """
        Compute fraction of steps that revisit a previous node.
        
        Returns:
            Revisitation rate in [0, 1]
        """
        if len(self.steps) <= 1:
            return 0.0
        
        seen: set[str] = set()
        revisits = 0
        
        for step in self.steps:
            if step.node_id in seen:
                revisits += 1
            seen.add(step.node_id)
        
        return revisits / len(self.steps)
    
    def detect_loops(self, min_length: int = 2) -> list[list[str]]:
        """
        Detect repeated subsequences (loops) in the trajectory.
        
        Args:
            min_length: Minimum loop length to detect
        
        Returns:
            List of detected loops (each loop is a list of node IDs)
        """
        if len(self.steps) < min_length * 2:
            return []
        
        sequence = self.node_sequence
        loops: list[list[str]] = []
        
        # Simple loop detection: find repeated subsequences
        for length in range(min_length, len(sequence) // 2 + 1):
            for i in range(len(sequence) - length * 2 + 1):
                subseq = sequence[i:i + length]
                # Check if this subsequence repeats immediately after
                if sequence[i + length:i + length * 2] == subseq:
                    if subseq not in loops:
                        loops.append(subseq)
        
        return loops
    
    def compute_diversity(self) -> float:
        """
        Compute Shannon entropy of node visit distribution.
        
        Higher values indicate more diverse exploration.
        
        Returns:
            Entropy value (0 if only one node visited)
        """
        if not self.steps:
            return 0.0
        
        counts = self.get_revisits()
        total = len(self.steps)
        
        entropy = 0.0
        for count in counts.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        
        return entropy
    
    def get_valence_trajectory(
        self,
        graph: MemorialDecisionGraph,
        feature_idx: int = 0,
    ) -> list[float]:
        """
        Extract feature values across the trajectory.
        
        Useful for tracking how a specific feature (e.g., emotional valence)
        changes over time.
        
        Args:
            graph: The MemorialDecisionGraph containing the nodes
            feature_idx: Index of the feature to extract
        
        Returns:
            List of feature values in trajectory order
        """
        values = []
        for step in self.steps:
            node = graph.get_node(step.node_id)
            if node is not None and hasattr(node, 'features'):
                if feature_idx < len(node.features):
                    values.append(float(node.features[feature_idx]))
                else:
                    values.append(float('nan'))
            else:
                values.append(float('nan'))
        return values
    
    def get_reward_trajectory(self) -> list[float]:
        """Get list of rewards in trajectory order."""
        return [step.reward for step in self.steps]
    
    def get_cumulative_reward(self) -> list[float]:
        """Get cumulative reward at each step."""
        cumulative = []
        total = 0.0
        for step in self.steps:
            total += step.reward
            cumulative.append(total)
        return cumulative
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "steps": [step.to_dict() for step in self.steps],
            "_start_time": self._start_time,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trajectory:
        """Deserialize from dictionary."""
        traj = cls(
            steps=[Step.from_dict(s) for s in data.get("steps", [])]
        )
        traj._start_time = data.get("_start_time", 0.0)
        return traj
    
    def copy(self) -> Trajectory:
        """Create a shallow copy of the trajectory."""
        new_traj = Trajectory()
        new_traj.steps = self.steps.copy()
        new_traj._start_time = self._start_time
        return new_traj


class Episode(Trajectory):
    """
    A complete episode with start and terminal states.
    
    Extends Trajectory with episode-specific metadata like
    outcome and completion status.
    
    Attributes:
        start_node_id: ID of the starting node
        terminal_node_id: ID of the terminal node (if reached)
        outcome: Episode outcome ("success", "failure", "timeout", etc.)
    
    Example:
        >>> episode = Episode(start_node_id="start")
        >>> episode.append("start", reward=0.0)
        >>> episode.append("goal", reward=10.0)
        >>> episode.set_terminal("goal", outcome="success")
        >>> episode.is_complete
        True
    """
    
    def __init__(
        self,
        start_node_id: str | None = None,
        steps: list[Step] | None = None,
    ) -> None:
        """
        Initialize an episode.
        
        Args:
            start_node_id: ID of the starting node
            steps: Optional initial list of steps
        """
        super().__init__(steps)
        self.start_node_id = start_node_id
        self.terminal_node_id: str | None = None
        self.outcome: str | None = None
    
    @property
    def is_complete(self) -> bool:
        """Whether the episode reached a terminal state."""
        return self.terminal_node_id is not None
    
    def set_terminal(
        self,
        node_id: str,
        outcome: str = "complete",
    ) -> None:
        """
        Mark the episode as complete.
        
        Args:
            node_id: ID of the terminal node
            outcome: Episode outcome
        """
        self.terminal_node_id = node_id
        self.outcome = outcome
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        data = super().to_dict()
        data.update({
            "start_node_id": self.start_node_id,
            "terminal_node_id": self.terminal_node_id,
            "outcome": self.outcome,
        })
        return data
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Episode:
        """Deserialize from dictionary."""
        episode = cls(
            start_node_id=data.get("start_node_id"),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
        )
        episode._start_time = data.get("_start_time", 0.0)
        episode.terminal_node_id = data.get("terminal_node_id")
        episode.outcome = data.get("outcome")
        return episode
    
    def __repr__(self) -> str:
        """String representation."""
        status = "complete" if self.is_complete else "incomplete"
        return (
            f"Episode(steps={len(self.steps)}, "
            f"total_reward={self.total_reward:.2f}, "
            f"status={status})"
        )
