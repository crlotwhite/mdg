"""
MDG Example: Basic Usage

Demonstrates the core functionality of the Memorial Decision Graph library.

Run:
    uv run python examples/01_basic_usage.py
"""

from mdg import (
    MemorialDecisionGraph,
    TransitionParameters,
    LearningParameters,
)


def main() -> None:
    """Basic MDG example."""
    print("=" * 60)
    print("MDG Example: Basic Usage")
    print("=" * 60)
    
    # Create a decision graph
    graph = MemorialDecisionGraph()
    
    # Define mental states with feature vectors
    # Features could represent: [valence, arousal, engagement]
    print("\n1. Creating mental states...")
    
    # Starting state: neutral mood
    start = graph.add_thought(
        features=[0.5, 0.5, 0.5],
        metadata={"label": "neutral", "description": "Neutral starting state"}
    )
    print(f"   Created start state: {start.id[:8]}...")
    
    # Option A: High reward, high effort
    option_a = graph.add_thought(
        features=[0.9, 0.7, 0.8],
        metadata={"label": "motivated", "description": "High effort, high reward path"}
    )
    print(f"   Created option A: {option_a.id[:8]}...")
    
    # Option B: Low reward, low effort
    option_b = graph.add_thought(
        features=[0.6, 0.3, 0.4],
        metadata={"label": "passive", "description": "Low effort, low reward path"}
    )
    print(f"   Created option B: {option_b.id[:8]}...")
    
    # Terminal states
    success = graph.add_thought(
        features=[1.0, 0.8, 0.9],
        metadata={"label": "success", "description": "Achievement state"}
    )
    
    comfort = graph.add_thought(
        features=[0.7, 0.2, 0.5],
        metadata={"label": "comfort", "description": "Comfortable but unfulfilled"}
    )
    
    # Add transitions with rewards and costs
    print("\n2. Adding transitions...")
    
    # From start
    graph.add_edge(start, option_a, reward=0.0, cost=0.5, metadata={"action": "initiate_effort"})
    graph.add_edge(start, option_b, reward=0.0, cost=0.1, metadata={"action": "stay_passive"})
    
    # From options to outcomes
    graph.add_edge(option_a, success, reward=10.0, cost=1.0, metadata={"action": "complete_task"})
    graph.add_edge(option_b, comfort, reward=3.0, cost=0.0, metadata={"action": "relax"})
    
    print(f"   Graph has {graph.n_nodes} nodes and {graph.n_edges} edges")
    
    # Compute transition probabilities
    print("\n3. Computing transition probabilities from start...")
    
    probs = graph.compute_transition_probs(start.id)
    for node_id, prob in probs.items():
        node = graph.get_node(node_id)
        if node and node.metadata:
            label = node.metadata.get("label", "unknown")
        else:
            label = "unknown"
        print(f"   P(→ {label}): {prob:.3f}")
    
    # Sample a transition
    print("\n4. Sampling transitions...")
    for i in range(3):
        next_node, edge, reward = graph.sample_transition(start.id)
        if next_node and next_node.metadata:
            label = next_node.metadata.get("label", "unknown")
        else:
            label = "unknown"
        print(f"   Sample {i+1}: → {label} (reward: {reward:.2f})")
    
    # Simulate an episode
    print("\n5. Simulating an episode...")
    episode = graph.simulate_episode(start.id, max_steps=10)
    
    print(f"   Steps taken: {len(episode.steps)}")
    print(f"   Total reward: {episode.total_reward:.2f}")
    print(f"   Completed: {episode.is_complete}")
    
    print("\n   Trajectory:")
    for i, step in enumerate(episode.steps):
        if step.edge_id:
            from_id, to_id = step.edge_id
            from_node = graph.get_node(from_id)
            to_node = graph.get_node(to_id)
            from_label = from_node.metadata.get("label", "?") if from_node and from_node.metadata else "?"
            to_label = to_node.metadata.get("label", "?") if to_node and to_node.metadata else "?"
            print(f"   {i+1}. {from_label} → {to_label} (r={step.reward:.1f})")
    
    # Customize parameters
    print("\n6. Using custom parameters...")
    
    custom_params = TransitionParameters(
        reward_sensitivity=1.5,      # More reward-driven
        discount_factor=0.95,        # Moderate patience
        inverse_temperature=3.0,     # More deterministic
    )
    
    from mdg import GraphParameters
    graph_custom = MemorialDecisionGraph(
        default_params=GraphParameters(transition=custom_params)
    )
    # ... would build same graph with different decision-making style
    
    print("   Created graph with custom parameters:")
    print(f"   - reward_sensitivity: {custom_params.reward_sensitivity}")
    print(f"   - discount_factor: {custom_params.discount_factor}")
    print(f"   - inverse_temperature: {custom_params.inverse_temperature}")
    
    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
