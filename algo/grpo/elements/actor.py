import functools

from core.elements.actor import Actor, create_actor as base_create_actor


class GRPOActor(Actor):
    """
    GRPO Actor for collecting rollouts.
    
    The actor collects trajectories and computes group-relative advantages
    for the GRPO algorithm.
    """
    pass


def create_actor(config, env, agent, name='grpo'):
    """Create a GRPO actor."""
    return base_create_actor(
        config=config,
        env=env,
        agent=agent,
        name=name
    )


# Export create_actor function
create_actor = functools.partial(create_actor, name='grpo')
