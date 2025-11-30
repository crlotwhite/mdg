"""
MDG Example: Latent Nodes (Ghost Nodes)

Demonstrates the use of latent (ghost) nodes to model
unconscious influences on decision-making.

Run:
    uv run python examples/04_latent_nodes.py
"""

from mdg import (
    MemorialDecisionGraph,
    LatentNode,
    InfluenceType,
    LatentParameters,
)


def main() -> None:
    """Demonstrate latent nodes."""
    print("=" * 60)
    print("MDG Example: Latent Nodes (Ghost Nodes)")
    print("=" * 60)
    
    print("""
Latent nodes represent unconscious or implicit factors that
influence decision-making without being directly observable.
    
Examples:
- Past trauma affecting current choices
- Implicit biases shaping preferences
- Habitual patterns driving behavior
""")
    
    # Create a decision graph
    graph = MemorialDecisionGraph()
    
    # Create conscious thought nodes
    print("\n1. Creating conscious thought nodes...")
    
    neutral = graph.add_thought(
        features=[0.5, 0.5, 0.5],
        metadata={"label": "neutral_state"}
    )
    
    social_option = graph.add_thought(
        features=[0.6, 0.7, 0.8],
        metadata={"label": "social_event"}
    )
    
    avoid_option = graph.add_thought(
        features=[0.4, 0.2, 0.3],
        metadata={"label": "stay_home"}
    )
    
    # Create latent nodes representing unconscious influences
    print("\n2. Creating latent (ghost) nodes...")
    
    # Past negative social experience (inhibitory influence on reward)
    trauma = graph.add_latent(
        influence_type=InfluenceType.REWARD_BIAS,
        parameters=LatentParameters(
            value=0.5,  # Reduced reward sensitivity
            bounds=(0.0, 1.0),
            learnable=False,
        ),
        metadata={
            "label": "past_social_trauma",
            "description": "Unconscious memory reducing social reward"
        }
    )
    print(f"   Created trauma ghost: type={trauma.influence_type.value}")
    
    # Safety schema affecting effort/avoidance
    safety_schema = graph.add_latent(
        influence_type=InfluenceType.EFFORT_SENSITIVITY,
        parameters=LatentParameters(
            value=0.3,  # Lower effort sensitivity at home
            bounds=(0.0, 2.0),
        ),
        metadata={
            "label": "safety_schema",
            "description": "Learned association between home and safety"
        }
    )
    print(f"   Created safety schema: type={safety_schema.influence_type.value}")
    
    # Implicit social drive affecting exploration
    social_drive = graph.add_latent(
        influence_type=InfluenceType.EXPLORATION_BIAS,
        parameters=LatentParameters(
            value=1.5,  # Moderate exploration tendency
            bounds=(0.0, 5.0),
        ),
        metadata={
            "label": "social_drive",
            "description": "Innate need for social connection"
        }
    )
    print(f"   Created social drive: type={social_drive.influence_type.value}")
    
    # Add transitions
    print("\n3. Adding transitions...")
    graph.add_edge(neutral, social_option, reward=5.0, cost=0.5)
    graph.add_edge(neutral, avoid_option, reward=2.0, cost=0.0)
    
    # Display graph structure
    print(f"\n4. Graph structure:")
    print(f"   Thought nodes: {graph.n_thoughts}")
    print(f"   Latent nodes:  {graph.n_latents}")
    print(f"   Total edges:   {graph.n_edges}")
    
    # Explain the influence types
    print("\n5. Influence Types Explained:")
    print("""
    EXCITATORY: Increases the likelihood of associated transitions
                Example: Positive memories make you more likely to revisit

    INHIBITORY: Decreases the likelihood of associated transitions  
                Example: Fear memories make you avoid similar situations

    MODULATORY: Affects the sensitivity/intensity of processing
                Example: Mood state modulates reward sensitivity

    BIASING:    Shifts the baseline probability of transitions
                Example: Habits bias toward familiar choices
""")
    
    # Serialize and show structure
    print("\n6. Latent node details:")
    for node in graph.get_latents():
        label = node.metadata.get('label', 'unknown') if node.metadata else 'unknown'
        print(f"\n   {label}:")
        print(f"     Type:     {node.influence_type.value}")
        print(f"     Value:    {node.parameters.value}")
        print(f"     Bounds:   {node.parameters.bounds}")
    
    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)
    print("""
Note: The current implementation stores latent nodes but their
influence on transition probabilities requires additional
implementation of influence propagation mechanisms.
""")


if __name__ == "__main__":
    main()
