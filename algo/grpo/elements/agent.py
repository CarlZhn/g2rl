import functools

from core.elements.agent import Agent, create_agent as base_create_agent
from algo.grpo.elements.model import create_model
from algo.grpo.elements.loss import create_loss
from algo.grpo.elements.trainer import create_trainer
from algo.grpo.elements.strategy import create_strategy
from algo.grpo.elements.buffer import create_buffer


def create_agent(config, env_stats, name='grpo'):
    """
    Create a GRPO agent.
    
    GRPO (Group Relative Policy Optimization) is a reinforcement learning algorithm
    that eliminates the need for a value function by using group-relative advantages.
    
    Key differences from PPO:
    1. No critic network required (value function is optional)
    2. Advantages are computed by normalizing rewards within groups of samples
    3. More sample efficient for tasks where multiple samples can be generated
       from the same initial state/prompt
    
    Args:
        config: Configuration dictionary
        env_stats: Environment statistics (obs_shape, action_dim, etc.)
        name: Name of the agent
        
    Returns:
        Agent configured for GRPO
    """
    return base_create_agent(
        config=config,
        env_stats=env_stats,
        model_fn=create_model,
        loss_fn=create_loss,
        trainer_fn=create_trainer,
        strategy_fn=create_strategy,
        buffer_fn=create_buffer,
        name=name
    )


# Export create_agent function
create_agent = functools.partial(create_agent, name='grpo')
