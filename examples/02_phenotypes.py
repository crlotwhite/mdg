"""
MDG Example: Psychiatric Phenotypes

Demonstrates the use of pre-configured psychiatric phenotype presets
to model different decision-making patterns.

⚠️ DISCLAIMER: This is for EDUCATIONAL purposes only.
These are simplified models and NOT for clinical use.

Run:
    uv run python examples/02_phenotypes.py
"""

from mdg import (
    MemorialDecisionGraph,
    ADHDProfile,
    DepressionProfile,
    AnxietyProfile,
    GraphParameters,
    TransitionParameters,
    LearningParameters,
    PsychiatricPhenotype,
)
from mdg.phenotypes import PhenotypeSeverity


def create_decision_scenario(params: GraphParameters) -> MemorialDecisionGraph:
    """Create a standard decision scenario with given parameters."""
    graph = MemorialDecisionGraph(default_params=params)
    
    # Starting state
    start = graph.add_thought(
        features=[0.5, 0.5, 0.5],
        metadata={"label": "start"}
    )
    
    # Immediate reward option (smaller, now)
    immediate = graph.add_thought(
        features=[0.7, 0.6, 0.6],
        metadata={"label": "immediate_reward"}
    )
    
    # Delayed reward option (larger, later)
    delayed = graph.add_thought(
        features=[0.5, 0.4, 0.7],
        metadata={"label": "delayed_work"}
    )
    
    # Outcomes
    small_gain = graph.add_thought(
        features=[0.6, 0.3, 0.5],
        metadata={"label": "small_gain"}
    )
    
    large_gain = graph.add_thought(
        features=[0.9, 0.7, 0.9],
        metadata={"label": "large_gain"}
    )
    
    # Transitions
    graph.add_edge(start, immediate, reward=3.0, cost=0.0)  # Easy, immediate
    graph.add_edge(start, delayed, reward=0.0, cost=1.0)    # Effortful, delayed payoff
    graph.add_edge(immediate, small_gain, reward=2.0, cost=0.0)
    graph.add_edge(delayed, large_gain, reward=10.0, cost=0.5)
    
    return graph


def analyze_phenotype(name: str, profile: PsychiatricPhenotype) -> None:
    """Analyze decision patterns for a phenotype."""
    print(f"\n{'='*50}")
    print(f"{name} Profile")
    print(f"{'='*50}")
    
    # Get parameters
    trans = profile.get_transition_parameters()
    learn = profile.get_learning_parameters()
    
    print(f"\nTransition Parameters:")
    print(f"  Reward sensitivity:  {trans.reward_sensitivity:.2f}")
    print(f"  Effort sensitivity:  {trans.effort_sensitivity:.2f}")
    print(f"  Discount factor:     {trans.discount_factor:.2f}")
    print(f"  Hyperbolic k:        {trans.hyperbolic_k:.3f}")
    print(f"  Inverse temperature: {trans.inverse_temperature:.2f}")
    
    print(f"\nLearning Parameters:")
    print(f"  α+ (positive):       {learn.learning_rate_positive:.3f}")
    print(f"  α- (negative):       {learn.learning_rate_negative:.3f}")
    print(f"  Asymmetry (α+/α-):   {learn.learning_rate_positive/learn.learning_rate_negative:.2f}")
    
    # Create scenario and simulate
    params = profile.get_graph_parameters()
    graph = create_decision_scenario(params)
    
    # Get start node
    start_id = None
    for node in graph.get_thoughts():
        if node.metadata and node.metadata.get("label") == "start":
            start_id = node.id
            break
    
    if start_id is None:
        return
    
    # Compute probabilities
    probs = graph.compute_transition_probs(start_id)
    
    print(f"\nDecision Probabilities from start:")
    for node_id, prob in probs.items():
        node = graph.get_node(node_id)
        if node and node.metadata:
            label = node.metadata.get("label", "?")
        else:
            label = "?"
        print(f"  P({label}): {prob:.3f}")
    
    # Simulate multiple episodes
    immediate_count = 0
    delayed_count = 0
    n_simulations = 100
    
    for _ in range(n_simulations):
        next_node, edge, reward = graph.sample_transition(start_id)
        if next_node and next_node.metadata:
            label = next_node.metadata.get("label", "")
        else:
            label = ""
        
        if "immediate" in label:
            immediate_count += 1
        elif "delayed" in label:
            delayed_count += 1
    
    print(f"\nSimulation Results ({n_simulations} trials):")
    print(f"  Chose immediate: {immediate_count:3d} ({100*immediate_count/n_simulations:.0f}%)")
    print(f"  Chose delayed:   {delayed_count:3d} ({100*delayed_count/n_simulations:.0f}%)")


def main() -> None:
    """Demonstrate psychiatric phenotypes."""
    print("=" * 60)
    print("MDG Example: Psychiatric Phenotypes")
    print("=" * 60)
    print()
    print("⚠️  DISCLAIMER: These are simplified educational models.")
    print("    NOT for clinical diagnosis or treatment decisions.")
    
    # Neurotypical baseline (default parameters)
    print("\n" + "=" * 50)
    print("Neurotypical Baseline")
    print("=" * 50)
    print("\nUsing default MDG parameters as baseline.")
    baseline = GraphParameters(
        transition=TransitionParameters(),
        learning=LearningParameters(),
    )
    trans = baseline.transition
    print(f"\nTransition Parameters:")
    print(f"  Reward sensitivity:  {trans.reward_sensitivity:.2f}")
    print(f"  Effort sensitivity:  {trans.effort_sensitivity:.2f}")
    print(f"  Discount factor:     {trans.discount_factor:.2f}")
    print(f"  Inverse temperature: {trans.inverse_temperature:.2f}")
    
    # ADHD Profile
    analyze_phenotype("ADHD", ADHDProfile(severity=PhenotypeSeverity.MODERATE))
    
    # Depression Profile
    analyze_phenotype("Depression", DepressionProfile(severity=PhenotypeSeverity.MODERATE))
    
    # Anxiety Profile
    analyze_phenotype("Anxiety", AnxietyProfile(severity=PhenotypeSeverity.MODERATE))
    
    # Severity comparison
    print("\n" + "=" * 60)
    print("Severity Comparison: ADHD")
    print("=" * 60)
    
    for severity in PhenotypeSeverity:
        profile = ADHDProfile(severity=severity)
        params = profile.get_transition_parameters()
        print(f"\n{severity.value.upper()}:")
        print(f"  Discount factor: {params.discount_factor:.3f}")
        print(f"  Hyperbolic k:    {params.hyperbolic_k:.3f}")
    
    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
