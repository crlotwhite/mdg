# Memorial Decision Graph (MDG): Theoretical Foundations

> **⚠️ DISCLAIMER**: This framework is intended for **educational and research purposes only**. It is NOT a diagnostic or therapeutic tool and must NOT be used for clinical decision-making or treatment of psychiatric conditions.

---

## 1. Introduction and Motivation

### 1.1 The Problem

Human life can be conceptualized as a **continuous stream of choices and mental states**. At any moment, an individual occupies a particular conscious state—a combination of situational context, emotional valence, cognitive content, and behavioral tendencies. From this state, multiple possible transitions exist: actions to take, thoughts to pursue, emotions to regulate (or not).

Traditional computational models in psychiatry (MDP, POMDP, Active Inference) excel at modeling specific decision tasks but often lack an explicit representation of the **memorial/historical structure** of lived experience—how past states shape current transitions, how patterns of thought become entrenched, and how "ghost" influences (latent biases, priors) invisibly guide behavior.

### 1.2 The MDG Approach

The **Memorial Decision Graph (MDG)** provides a unifying data structure that:

1. Represents conscious mental states as **nodes** in a directed graph
2. Represents transitions/choices as **edges** with probabilistic and value-laden properties
3. Incorporates **latent/ghost nodes** that model unconscious influences on transitions
4. Supports **temporal trajectories** that capture the sequential unfolding of experience
5. Parameterizes the graph in ways that map onto computational psychiatry constructs

---

## 2. Positioning MDG Within Computational Frameworks

### 2.1 Comparison with Existing Frameworks

| Framework | State Representation | Transition Model | Observations | Key Mechanism |
|-----------|---------------------|------------------|--------------|---------------|
| **MDP** | Discrete/continuous states $s \in \mathcal{S}$ | $P(s'|s,a)$ transition matrix | Fully observable | Bellman optimality |
| **POMDP** | Hidden states + belief states $b(s)$ | $P(s'|s,a)$, $P(o|s)$ | Partial observations | Belief updating |
| **Active Inference** | Generative model states | Expected free energy minimization | Sensory observations | Precision-weighted prediction errors |
| **HGF** | Hierarchical hidden states $x^{(k)}$ | Gaussian random walk at each level | Continuous outcomes | Volatility-modulated learning |
| **MDG** | ThoughtNodes + LatentNodes | DecisionEdges with RL/Bayesian params | Graph structure itself | Memorial traces + parameter modulation |

### 2.2 What MDG Adds

1. **Explicit Graph Structure**: Unlike MDP/POMDP which define state spaces abstractly, MDG maintains an explicit graph that can be inspected, visualized, and analyzed.

2. **Memorial Traces**: The graph preserves history—which states were visited, in what order, how often. This enables analysis of rumination loops, avoidance patterns, and habit formation.

3. **Dual Node Types**: Separation of conscious (ThoughtNode) and latent (LatentNode) representations allows modeling of how unconscious biases influence conscious transitions.

4. **Parameter Interpretability**: Graph parameters map directly to computational psychiatry constructs, enabling "computational phenotyping."

### 2.3 Relationship Diagram

```
                    ┌─────────────────────────────────────────┐
                    │         Computational Psychiatry        │
                    └─────────────────────────────────────────┘
                                        │
            ┌───────────────────────────┼───────────────────────────┐
            │                           │                           │
            ▼                           ▼                           ▼
    ┌───────────────┐          ┌───────────────┐          ┌───────────────┐
    │      MDP      │          │    POMDP      │          │Active Inference│
    │  (Full obs)   │          │ (Partial obs) │          │  (Free Energy) │
    └───────────────┘          └───────────────┘          └───────────────┘
            │                           │                           │
            └───────────────────────────┼───────────────────────────┘
                                        │
                                        ▼
                    ┌─────────────────────────────────────────┐
                    │    Memorial Decision Graph (MDG)        │
                    │  ┌─────────────────────────────────┐    │
                    │  │ • ThoughtNodes (conscious)      │    │
                    │  │ • LatentNodes (unconscious)     │    │
                    │  │ • DecisionEdges (transitions)   │    │
                    │  │ • Trajectories (lived history)  │    │
                    │  └─────────────────────────────────┘    │
                    └─────────────────────────────────────────┘
```

---

## 3. Core Components: Mathematical Definitions

### 3.1 ThoughtNode (Conscious State Node)

A **ThoughtNode** represents a discrete conscious mental state at a given moment.

#### Definition

$$\text{ThoughtNode } n = (id, t, \mathbf{f}, \mathbf{v}, \mathcal{M})$$

Where:
- $id \in \mathbb{N}$: Unique identifier
- $t \in \mathbb{R}_{\geq 0}$: Timestamp or time index (optional)
- $\mathbf{f} \in \mathbb{R}^{d_f}$: Feature vector encoding the state
- $\mathbf{v} \in \mathbb{R}^{d_v}$: Value vector (expected rewards, Q-values for available actions)
- $\mathcal{M}$: Metadata dictionary (natural language descriptions, tags, etc.)

#### Feature Vector Dimensions (Example)

| Dimension | Description | Range | Example |
|-----------|-------------|-------|---------|
| $f_1$ | Emotional valence | $[-1, 1]$ | $-0.7$ (negative) |
| $f_2$ | Arousal level | $[0, 1]$ | $0.8$ (high arousal) |
| $f_3$ | Cognitive load | $[0, 1]$ | $0.6$ (moderate load) |
| $f_4$ | Environmental threat | $[0, 1]$ | $0.3$ (low threat) |
| $f_5$ | Social context | $[0, 1]$ | $0.5$ (neutral) |
| $f_6$ | Task engagement | $[0, 1]$ | $0.2$ (low engagement) |

### 3.2 LatentNode (Ghost Node / Unconscious Influence)

A **LatentNode** represents a latent factor that is not directly conscious but influences transitions between ThoughtNodes.

#### Definition

$$\text{LatentNode } \ell = (id, \mathbf{z}, \tau, \boldsymbol{\theta})$$

Where:
- $id \in \mathbb{N}$: Unique identifier
- $\mathbf{z} \in \mathbb{R}^{d_z}$: Latent state vector
- $\tau \in \mathcal{T}$: Influence type (enumerated)
- $\boldsymbol{\theta}$: Parameters governing influence on transitions

#### Influence Types ($\tau$)

| Type | Symbol | Description | Affected Computation |
|------|--------|-------------|---------------------|
| `REWARD_BIAS` | $\rho$ | Scales reward signals | $r' = \rho \cdot r$ |
| `THREAT_PRIOR` | $\pi_{threat}$ | Prior probability of threat | $P(threat) = \sigma(\pi_{threat} + \text{evidence})$ |
| `TEMPORAL_DISCOUNT` | $\gamma, k$ | Discounts future rewards | $V = \sum_t \gamma^t r_t$ or $V = \frac{A}{1+kD}$ |
| `LEARNING_RATE` | $\alpha$ | Speed of value updating | $Q \leftarrow Q + \alpha \cdot \delta$ |
| `EXPLORATION_BIAS` | $\beta$ | Exploration vs exploitation | $P(a) \propto \exp(\beta \cdot Q_a)$ |
| `ATTENTION_WEIGHT` | $\omega$ | Selective attention to features | $\mathbf{f}' = \omega \odot \mathbf{f}$ |
| `EFFORT_SENSITIVITY` | $s$ | Sensitivity to effort costs | $V = \frac{R}{(E+1)^s}$ |

#### Ghost Node Semantics

The term "Ghost Node" emphasizes that these latent factors:
1. Are **not consciously accessible** to the agent
2. **Invisibly shape** transition probabilities and value computations
3. May represent **stable traits** (personality, learned biases) or **transient states** (mood, intoxication)

### 3.3 DecisionEdge (Transition/Choice Edge)

A **DecisionEdge** represents a possible transition from one node to another.

#### Definition

$$\text{DecisionEdge } e = (n_s, n_t, p, r, c, u, \mathcal{A})$$

Where:
- $n_s$: Source node (ThoughtNode or LatentNode)
- $n_t$: Target node (ThoughtNode)
- $p \in [0, 1]$: Transition probability (or logit $\in \mathbb{R}$)
- $r \in \mathbb{R}$: Immediate reward
- $c \in \mathbb{R}_{\geq 0}$: Cost (effort, risk)
- $u \in \mathbb{R}_{\geq 0}$: Uncertainty
- $\mathcal{A}$: Action metadata (name, description)

#### Edge Types

1. **Action Edge** (ThoughtNode → ThoughtNode): Represents a deliberate choice or action
2. **Drift Edge** (ThoughtNode → ThoughtNode): Represents spontaneous/automatic transition
3. **Influence Edge** (LatentNode → ThoughtNode): Represents latent modulation of state
4. **Modulation Edge** (LatentNode → DecisionEdge): Represents latent modulation of transition

### 3.4 Transition Probability Computation

The probability of transitioning from state $n_i$ to state $n_j$ is computed as:

$$P(n_j | n_i) = \frac{\exp(\beta \cdot Q(n_i, n_j))}{\sum_{k \in \mathcal{N}(n_i)} \exp(\beta \cdot Q(n_i, n_k))}$$

Where:
- $\mathcal{N}(n_i)$: Set of nodes reachable from $n_i$
- $Q(n_i, n_j)$: Action-value for transitioning from $n_i$ to $n_j$
- $\beta$: Inverse temperature (exploration parameter from LatentNode)

The Q-value incorporates edge properties and latent influences:

$$Q(n_i, n_j) = \rho \cdot r_{ij} - c_{ij} - \lambda \cdot u_{ij} + \gamma \cdot V(n_j)$$

Where:
- $\rho$: Reward sensitivity (from LatentNode)
- $\lambda$: Uncertainty aversion coefficient
- $\gamma$: Temporal discount factor (from LatentNode)
- $V(n_j)$: Estimated value of target node

---

## 4. Learning and Update Rules

### 4.1 Q-Learning Update (Primary)

After observing a transition $n_i \rightarrow n_j$ with reward $r$:

$$Q(n_i, n_j) \leftarrow Q(n_i, n_j) + \alpha \cdot \delta$$

Where the prediction error $\delta$ is:

$$\delta = r + \gamma \cdot \max_{k} Q(n_j, n_k) - Q(n_i, n_j)$$

#### Asymmetric Learning Rates

For psychiatric modeling, we support asymmetric learning:

$$\alpha = \begin{cases} \alpha^+ & \text{if } \delta > 0 \text{ (positive surprise)} \\ \alpha^- & \text{if } \delta < 0 \text{ (negative surprise)} \end{cases}$$

### 4.2 Rescorla-Wagner Update (Associative)

For associative learning between states:

$$V(n) \leftarrow V(n) + \alpha \cdot (\lambda - V(n))$$

Where $\lambda$ is the actual outcome (reward/punishment received).

### 4.3 HGF Extension Point (Bayesian)

For future Bayesian extensions, the framework supports precision-weighted prediction errors:

$$\hat{x}^{(k)} \leftarrow \hat{x}^{(k)} + \frac{\hat{\pi}^{(k-1)}}{\hat{\pi}^{(k)}} \cdot \delta^{(k-1)}$$

Where:
- $\hat{\pi}^{(k)}$: Precision (inverse variance) at level $k$
- $\delta^{(k)}$: Prediction error at level $k$

---

## 5. Trajectory and Memory

### 5.1 Trajectory Definition

A **Trajectory** is an ordered sequence of visited nodes with associated metadata:

$$\mathcal{T} = [(n_0, t_0, r_0), (n_1, t_1, r_1), \ldots, (n_T, t_T, r_T)]$$

Where:
- $n_i$: Node visited at step $i$
- $t_i$: Timestamp
- $r_i$: Reward received at step $i$

### 5.2 Memorial Metrics

The MDG supports computation of metrics that reveal patterns in trajectories:

| Metric | Definition | Clinical Relevance |
|--------|------------|-------------------|
| **Revisitation Rate** | $\frac{|\{i : n_i \in \text{visited before}\}|}{T}$ | Rumination, perseveration |
| **Loop Detection** | Cycles in visited subgraph | Obsessive patterns |
| **Diversity** | Entropy of node visit distribution | Exploration vs rigidity |
| **Valence Trajectory** | $[f_1(n_0), f_1(n_1), \ldots]$ | Mood dynamics |
| **Avoidance Index** | Frequency of high-cost edge avoidance | Anxiety-driven avoidance |

---

## 6. Computational Phenotypes: Psychiatric Parameter Mappings

### 6.1 ADHD Profile

**Theoretical Basis**: ADHD is characterized by altered reward processing, steep temporal discounting, and dysregulated exploration.

| Parameter | Typical Value | ADHD Value | Effect |
|-----------|--------------|------------|--------|
| Reward sensitivity ($\rho$) | 1.0 | 0.4–0.6 | Reduced response to rewards |
| Temporal discount ($k$) | 0.02 | 0.08–0.15 | Steep discounting of future rewards |
| Exploration ($\beta$) | 2.0 | 0.5–1.0 | Excessive exploration, reduced exploitation |
| Learning rate ($\alpha^+$) | 0.3 | 0.15–0.25 | Slower reward learning |
| Negative learning ($\alpha^-$) | 0.3 | 0.4–0.5 | Paradoxically enhanced punishment learning |

**MDG Manifestation**:
- Frequent switching between nodes (high trajectory diversity)
- Avoidance of edges leading to delayed rewards
- Reduced convergence to optimal paths

**Key References**:
- Hierarchical RL models of ADHD (Nature, 2023)
- Temporal discounting studies in ADHD populations

### 6.2 Depression Profile

**Theoretical Basis**: Depression involves reduced reward sensitivity, anhedonia, elevated effort sensitivity, and negative cognitive biases.

| Parameter | Typical Value | Depression Value | Effect |
|-----------|--------------|------------------|--------|
| Reward sensitivity ($\rho$) | 1.0 | 0.3–0.5 | Anhedonia |
| Effort sensitivity ($s$) | 1.0 | 1.5–2.5 | Avoidance of effortful actions |
| Learning rate ($\alpha^+$) | 0.3 | 0.1–0.2 | Impaired reward learning |
| Learning rate ($\alpha^-$) | 0.3 | 0.3–0.4 | Preserved/enhanced punishment learning |
| Exploration ($\beta$) | 2.0 | 3.0–5.0 | Reduced exploration (exploitation of known paths) |

**MDG Manifestation**:
- Narrow trajectory patterns (reduced exploration)
- Preference for low-effort edges despite lower rewards
- Loops in negatively-valenced regions (rumination)

**Key References**:
- Reinforcement learning disruptions in depression (JAMA Psychiatry)
- Effort-based decision making in depression

### 6.3 Anxiety Profile

**Theoretical Basis**: Anxiety involves elevated threat priors, impaired safety learning, and uncertainty intolerance.

| Parameter | Typical Value | Anxiety Value | Effect |
|-----------|--------------|---------------|--------|
| Threat prior ($\pi_{threat}$) | 0.2 | 0.5–0.8 | Overestimation of threat |
| Safety learning ($\alpha_{safety}$) | 0.35 | 0.15–0.25 | Slow extinction of threat |
| Uncertainty aversion ($\lambda$) | 0.5 | 1.5–2.5 | Avoidance of uncertain options |
| Exploration ($\beta$) | 2.0 | 3.0–4.0 | Reduced exploration |
| Starting bias ($z$) | 0.5 | 0.3–0.4 | Bias toward threat interpretation |

**MDG Manifestation**:
- Avoidance of edges with high uncertainty
- Persistent visitation of "safe" nodes
- Slow reduction of threat-related edge probabilities after safety signals

**Key References**:
- Threat learning and safety learning in anxiety (eLife)
- Intolerance of uncertainty models

### 6.4 Parameter Interaction Table

| Parameter | ADHD | Depression | Anxiety | Combined Effect |
|-----------|------|------------|---------|-----------------|
| $\rho$ (reward) | ↓ | ↓↓ | — | Reduced motivation |
| $k$ (discounting) | ↑↑ | ↑ | — | Preference for immediate |
| $\beta$ (exploration) | ↓↓ | ↑ | ↑ | Varies by condition |
| $\alpha^+$ (reward learn) | ↓ | ↓↓ | — | Slow positive learning |
| $\alpha^-$ (punish learn) | ↑ | — | ↑ | Enhanced negative learning |
| $\pi_{threat}$ | — | — | ↑↑ | Threat overestimation |
| $s$ (effort) | — | ↑↑ | — | Effort avoidance |

---

## 7. Graph Operations

### 7.1 Core Operations

| Operation | Description | Complexity |
|-----------|-------------|------------|
| `add_thought(features, metadata)` | Add ThoughtNode | O(1) |
| `add_latent(state, influence_type, params)` | Add LatentNode | O(1) |
| `add_edge(source, target, properties)` | Add DecisionEdge | O(1) |
| `get_transitions(node)` | Get outgoing edges | O(degree) |
| `compute_q_values(node)` | Compute Q for all actions | O(degree) |
| `sample_transition(node)` | Sample next state | O(degree) |
| `update_values(trajectory)` | Update Q-values from experience | O(|trajectory|) |

### 7.2 Trajectory Operations

| Operation | Description |
|-----------|-------------|
| `simulate(start, steps)` | Generate trajectory from start node |
| `replay(trajectory)` | Re-execute updates from trajectory |
| `analyze_loops()` | Detect and return cycles |
| `compute_metrics()` | Compute memorial metrics |

### 7.3 Analysis Operations

| Operation | Description |
|-----------|-------------|
| `to_adjacency_matrix()` | Export transition probabilities as matrix |
| `to_networkx()` | Export to NetworkX DiGraph |
| `visualize()` | Generate visualization |
| `compare_phenotypes(profile1, profile2)` | Compare parameter effects |

---

## 8. Implementation Considerations

### 8.1 Backend Abstraction

The MDG framework supports multiple computational backends:

```
┌──────────────────────────────────────────────┐
│           MDG High-Level API                 │
├──────────────────────────────────────────────┤
│           Backend Abstraction Layer          │
├─────────────┬─────────────┬─────────────────┤
│   NumPy     │   PyTorch   │   JAX           │
│  (default)  │  (optional) │  (optional)     │
└─────────────┴─────────────┴─────────────────┘
```

### 8.2 Key Design Decisions

1. **Composition over Inheritance**: MDG uses NetworkX internally via composition, not inheritance
2. **Lazy Computation**: Transition probabilities computed on-demand, not stored
3. **Immutable Nodes**: Node features are immutable after creation; updates create new nodes
4. **Trajectory as First-Class**: Trajectories are explicit objects, not just logs

---

## 9. Limitations and Future Directions

### 9.1 Current Limitations

1. **Discrete States**: Current formulation assumes discrete nodes; continuous state spaces require discretization
2. **Single-Agent**: No explicit multi-agent or social interaction modeling
3. **Simplified Dynamics**: LatentNode influences are static within episodes

### 9.2 Future Extensions

1. **Continuous State Spaces**: Integration with neural network function approximators
2. **Active Inference**: Full expected free energy formulation
3. **Hierarchical MDG**: Nested graphs for multi-scale temporal modeling
4. **Multi-Agent**: Social MDG for modeling interpersonal dynamics

---

## 10. Ethical Considerations

### 10.1 Intended Use

This framework is designed for:
- **Educational purposes**: Teaching computational psychiatry concepts
- **Research exploration**: Generating hypotheses about psychiatric mechanisms
- **Model development**: Prototyping computational models

### 10.2 Prohibited Use

This framework must NOT be used for:
- Clinical diagnosis of psychiatric conditions
- Treatment planning or therapeutic interventions
- Making decisions about individuals' mental health status
- Any application where model outputs affect real-world clinical care

### 10.3 Disclaimer

> The parameter values and phenotype mappings in this framework are **simplified approximations** based on research literature. They do not capture the full complexity of psychiatric conditions, which involve biological, psychological, social, and contextual factors far beyond what any computational model can represent. Real psychiatric assessment requires trained clinicians using validated instruments and clinical judgment.

---

## References

1. Mathys, C. et al. (2011). A Bayesian foundation for individual learning under uncertainty. *Frontiers in Human Neuroscience*.
2. Friston, K. (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*.
3. Rescorla, R. A., & Wagner, A. R. (1972). A theory of Pavlovian conditioning. *Classical Conditioning II*.
4. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*. MIT Press.
5. Huys, Q. J. M., et al. (2016). Computational psychiatry as a bridge from neuroscience to clinical applications. *Nature Neuroscience*.
6. Adams, R. A., et al. (2016). Computational Psychiatry: towards a mathematically informed understanding of mental illness. *Journal of Neurology, Neurosurgery & Psychiatry*.

---

*Document Version: 0.1.0*
*Last Updated: 2025-11-30*
*Status: Draft for Review*
