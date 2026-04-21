# GRPO (Group Relative Policy Optimization) Algorithm

This directory contains the implementation of GRPO (Group Relative Policy Optimization), a reinforcement learning algorithm that eliminates the need for a value function by using group-relative advantages.

## Overview

GRPO is a policy optimization algorithm inspired by PPO but with a key difference: instead of using a learned value function (critic) to estimate advantages, GRPO computes advantages by normalizing rewards within groups of samples generated from the same initial state or prompt.

### Key Features

1. **No Critic Required**: GRPO doesn't require training a separate value network, reducing memory and computation.
2. **Group-Relative Advantages**: Advantages are computed by comparing rewards within groups of samples.
3. **Sample Efficient**: Particularly effective when multiple samples can be generated from similar states (e.g., LLM prompting, simulated environments).
4. **PPO-style Clipping**: Uses similar clipping mechanisms as PPO for stable policy updates.

## Algorithm Details

### Advantage Computation

For each group of samples (e.g., trajectories from the same initial state):

```
advantage_i = (reward_i - mean(group_rewards)) / std(group_rewards)
```

This normalization ensures that:
- Samples with above-average rewards get positive advantages
- Samples with below-average rewards get negative advantages
- The scale is normalized for stable training

### Loss Function

The policy loss follows PPO's clipped surrogate objective:

```
L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
```

Where:
- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` is the probability ratio
- `A_t` is the group-relative advantage
- `ε` is the clipping parameter (typically 0.2)

## File Structure

```
grpo/
├── configs/
│   └── builtin.yaml      # Default configuration
├── elements/
│   ├── actor.py          # Actor for data collection
│   ├── agent.py          # Agent factory
│   ├── buffer.py         # Replay buffer with group advantage computation
│   ├── learner.py        # Learner component
│   ├── loss.py           # GRPO loss implementation
│   ├── model.py          # Policy model (value head optional)
│   ├── nn.py             # Neural network architectures
│   ├── strategy.py       # Training strategy
│   ├── trainer.py        # Trainer component
│   └── utils.py          # Utility functions
└── readme.md             # This file
```

## Configuration

Key configuration parameters in `configs/builtin.yaml`:

- `buffer.adv_type`: Set to `'grpo'` for group-relative advantages
- `buffer.group_size`: Number of samples per group (default: n_envs)
- `loss.clip_range`: Clipping parameter ε (default: 0.2)
- `loss.value_coef`: Weight for optional value loss (default: 0.5)
- `loss.entropy_coef`: Entropy regularization coefficient (default: 1e-3)

## Usage Example

```python
from algo.grpo.elements.agent import create_agent

# Create GRPO agent
agent = create_agent(config, env_stats)

# The agent can be used with the standard training loop
# Advantages will be automatically computed using group-relative normalization
```

## Comparison with PPO

| Aspect | PPO | GRPO |
|--------|-----|------|
| Value Function | Required | Optional |
| Advantage Estimation | GAE (Generalized Advantage Estimation) | Group-relative normalization |
| Memory Usage | Higher (stores value network) | Lower |
| Best For | General RL tasks | Tasks with natural grouping (LLM, simulation) |
| Training Stability | Very stable | Stable with proper group size |

## References

- DeepSeekMath Paper (GRPO introduction): https://arxiv.org/abs/2402.03300
- PPO Paper: https://arxiv.org/abs/1707.06347

## Notes

1. **Group Size**: Choose group size based on your task. For LLM training, this might be the number of completions per prompt. For RL environments, it could be the number of parallel environments.

2. **Value Head**: While GRPO doesn't require a value function, you can optionally include one for:
   - Auxiliary training signal
   - Hybrid modes (combining GRPO with GAE)
   - Monitoring explained variance

3. **Normalization**: GRPO relies on proper reward normalization within groups. Ensure your groups have sufficient variance for meaningful advantage computation.
