from core.elements.utils import get_data_format as base_get_data_format


def get_data_format(config, env_stats, model, use_rnn=False):
    """
    Get TensorSpecs for GRPO training.
    
    This function defines the data format expected by the GRPO trainer.
    """
    obs_shape = env_stats['obs_shape']
    obs_dtype = env_stats.get('obs_dtype', 'float32')
    
    # Base specs similar to PPO but adapted for GRPO
    TensorSpecs = dict(
        obs=((None, *obs_shape), obs_dtype, 'obs'),
        action=((None,), 'int32' if env_stats['is_action_discrete'] else 'float32', 'action'),
        traj_ret=((None,), 'float32', 'traj_ret'),
        advantage=((None,), 'float32', 'advantage'),
        logpi=((None,), 'float32', 'logpi'),
    )
    
    # Optional fields
    if use_rnn:
        TensorSpecs['state'] = 'state'
        TensorSpecs['mask'] = ((None,), 'float32', 'mask')
    else:
        TensorSpecs['state'] = None
        TensorSpecs['mask'] = None
    
    # Group rewards (optional, for monitoring)
    TensorSpecs['group_rewards'] = ((None,), 'float32', 'group_rewards')
    
    return TensorSpecs
