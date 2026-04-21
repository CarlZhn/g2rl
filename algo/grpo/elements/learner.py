import functools

from core.elements.learner import Learner, create_learner as base_create_learner


class GRPOLearner(Learner):
    """
    GRPO Learner for training the policy.
    
    The learner uses group-relative advantages instead of critic-based
    advantage estimation.
    """
    pass


def create_learner(config, agent, buffer, strategy, trainer, name='grpo'):
    """Create a GRPO learner."""
    return base_create_learner(
        config=config,
        agent=agent,
        buffer=buffer,
        strategy=strategy,
        trainer=trainer,
        name=name
    )


# Export create_learner function
create_learner = functools.partial(create_learner, name='grpo')
