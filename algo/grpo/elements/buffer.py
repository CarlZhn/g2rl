import time
import logging
import numpy as np

from core.decorator import config
from core.log import do_logging
from utility.utils import moments, standardize
from replay.utils import init_buffer, print_buffer


logger = logging.getLogger(__name__)


def compute_group_advantage(reward, group_size=None, mask=None, epsilon=1e-8):
    """
    Compute group-relative advantages for GRPO.
    
    GRPO computes advantages by normalizing rewards within groups of samples
    generated from the same prompt/observation, eliminating the need for a critic.
    
    Args:
        reward: Rewards for each sample [n_groups, samples_per_group] or [batch_size]
        group_size: Number of samples per group. If None, treats entire batch as one group
        mask: Optional mask for padding
        epsilon: Small constant for numerical stability
        
    Returns:
        advantage: Group-normalized advantages
        group_mean: Mean reward per group (for monitoring)
        group_std: Std reward per group (for monitoring)
    """
    original_shape = reward.shape
    
    if group_size is None:
        # Treat entire batch as one group
        group_mean = np.mean(reward, axis=-1, keepdims=True)
        group_std = np.std(reward, axis=-1, keepdims=True) + epsilon
        advantage = (reward - group_mean) / group_std
    else:
        # Reshape to [n_groups, samples_per_group]
        if len(reward.shape) == 1:
            n_samples = reward.shape[0]
            n_groups = n_samples // group_size
            reward_reshaped = reward[:n_groups * group_size].reshape(n_groups, group_size)
        else:
            reward_reshaped = reward
        
        # Compute mean and std within each group
        group_mean = np.mean(reward_reshaped, axis=-1, keepdims=True)
        group_std = np.std(reward_reshaped, axis=-1, keepdims=True) + epsilon
        
        # Normalize within each group
        advantage = (reward_reshaped - group_mean) / group_std
        
        # Reshape back to original shape if needed
        if len(original_shape) == 1 and len(advantage.shape) == 2:
            advantage = advantage.reshape(-1)[:original_shape[0]]
    
    if mask is not None:
        advantage = advantage * mask
    
    return advantage, group_mean.squeeze(-1), group_std.squeeze(-1)


def compute_gae(reward, discount, value, last_value, gamma, 
                gae_discount, norm_adv=False, mask=None, epsilon=1e-8):
    """Standard GAE computation (kept for compatibility)."""
    if last_value is not None:
        last_value = np.expand_dims(last_value, 1)
        next_value = np.concatenate([value[:, 1:], last_value], axis=1)
    else:
        next_value = value[:, 1:]
        value = value[:, :-1]
    assert value.shape == next_value.shape, (value.shape, next_value.shape)
    advs = delta = (reward + discount * gamma * next_value - value)
    next_adv = 0
    for i in reversed(range(advs.shape[1])):
        advs[:, i] = next_adv = (delta[:, i] 
            + discount[:, i] * gae_discount * next_adv)
    traj_ret = advs + value
    if norm_adv:
        advs = standardize(advs, mask=mask, epsilon=epsilon)
    return advs, traj_ret


def compute_indices(idxes, mb_idx, mb_size, N_MBS):
    start = mb_idx * mb_size
    end = (mb_idx + 1) * mb_size
    mb_idx = (mb_idx + 1) % N_MBS
    curr_idxes = idxes[start: end]
    return mb_idx, curr_idxes


def reshape_to_store(memory, n_envs, n_steps, sample_size=None):
    start_dim = 2 if sample_size else 1
    memory = {k: v.reshape(n_envs, n_steps, *v.shape[start_dim:])
        for k, v in memory.items()}
    return memory


def reshape_to_sample(memory, n_envs, n_steps, sample_size=None):
    batch_size = n_envs * n_steps
    if sample_size is not None:
        batch_size //= sample_size
        leading_dims = (batch_size, -1)
    else:
        leading_dims = (batch_size,)
    memory = {k: v.reshape(*leading_dims, *v.shape[2:])
            for k, v in memory.items()}
    return memory


class GRPOBuffer:
    @config
    def __init__(self):
        self._add_attributes()

    def _add_attributes(self):
        self._use_dataset = getattr(self, '_use_dataset', False)
        if self._use_dataset:
            do_logging(f'Dataset is used for data pipline', logger=logger)

        self._sample_size = getattr(self, '_sample_size', None)
        self._state_keys = getattr(self, '_state_keys', [])
        self._group_size = getattr(self, '_group_size', None)
        
        if self._sample_size:
            assert self._n_envs * self.N_STEPS % self._sample_size == 0, \
                f'{self._n_envs} * {self.N_STEPS} % {self._sample_size} != 0'
            size = self._n_envs * self.N_STEPS // self._sample_size
            do_logging(f'Sample size: {self._sample_size}', logger=logger)
        else:
            size = self._n_envs * self.N_STEPS
        self._size = size
        self._mb_size = size // self.N_MBS
        self._idxes = np.arange(size)
        self._shuffled_idxes = np.arange(size)
        self._memory = {}
        self._is_store_shape = True
        self._inferred_sample_keys = False
        self._norm_adv = getattr(self, '_norm_adv', 'group')
        self._epsilon = 1e-5
        if hasattr(self, 'N_VALUE_EPOCHS'):
            self.N_EPOCHS += self.N_VALUE_EPOCHS
        self.reset()
        do_logging(f'Batch size: {size}', logger=logger)
        do_logging(f'Mini-batch size: {self._mb_size}', logger=logger)

        self._sleep_time = 0.025
        self._sample_wait_time = 0
        self._epoch_idx = 0

    @property
    def batch_size(self):
        return self._mb_size

    def __getitem__(self, k):
        return self._memory[k]

    def __contains__(self, k):
        return k in self._memory
    
    def ready(self):
        return self._ready

    def reset(self):
        self.reshape_to_store()
        self._is_store_shape = True
        self._idx = 0
        self._mb_idx = 0
        self._epoch_idx = 0
        self._ready = False

    def add(self, **data):
        def add_data(data):
            for k, v in data.items():
                if isinstance(v, dict):
                    add_data(v)
                else:
                    self._memory[k][:, self._idx] = v

        if self._memory == {}:
            self._init_buffer(data)

        add_data(data)
        self._idx += 1

    def update(self, key, value, field='mb', mb_idxes=None):
        if field == 'mb':
            mb_idxes = self._curr_idxes if mb_idxes is None else mb_idxes
            self._memory[key][mb_idxes] = value
        elif field == 'all':
            assert self._memory[key].shape == value.shape, (self._memory[key].shape, value.shape)
            self._memory[key] = value
        else:
            raise ValueError(f'Unknown field: {field}. Valid fields: ("all", "mb")')

    def sample(self, sample_keys=None):
        if not self._ready:
            self._wait_to_sample()

        self._shuffle_indices()
        sample = self._sample(sample_keys)
        self._post_process_for_dataset()

        return sample

    def _wait_to_sample(self):
        while not self._ready:
            time.sleep(self._sleep_time)
            self._sample_wait_time += self._sleep_time

    def _shuffle_indices(self):
        if self.N_MBS > 1 and self._mb_idx == 0:
            np.random.shuffle(self._shuffled_idxes)
        
    def _sample(self, sample_keys=None):
        sample_keys = sample_keys or self._sample_keys
        self._mb_idx, self._curr_idxes = compute_indices(
            self._shuffled_idxes, self._mb_idx, 
            self._mb_size, self.N_MBS)

        sample = self._get_sample(sample_keys, self._curr_idxes)
        sample = self._process_sample(sample)

        return sample

    def _get_sample(self, sample_keys, idxes):
        return {k: self._memory[k][idxes, 0]
            if k in self._state_keys 
            else self._memory[k][idxes] 
            for k in sample_keys}
    
    def _process_sample(self, sample):
        # In GRPO, advantages are pre-computed, so no need to normalize here
        # unless using hybrid mode with GAE
        if 'advantage' in sample and self._norm_adv == 'minibatch':
            sample['advantage'] = standardize(
                sample['advantage'], mask=sample.get('life_mask'), 
                epsilon=self._epsilon)
        return sample
    
    def _post_process_for_dataset(self):
        if self._mb_idx == 0:
            self._epoch_idx += 1
            if self._epoch_idx == self.N_EPOCHS:
                self.reset()

    def finish(self, last_value=None):
        assert self._idx == self.N_STEPS, self._idx
        self.reshape_to_store()
        self.compute_advantage_return_in_memory(last_value)
        self.reshape_to_sample()

    def clear(self):
        self._memory = {}
        self.reset()

    def reshape_to_store(self):
        if not self._is_store_shape:
            self._memory = reshape_to_store(
                self._memory, self._n_envs, 
                self.N_STEPS, self._sample_size)
            self._is_store_shape = True

    def reshape_to_sample(self):
        if self._is_store_shape:
            self._memory = reshape_to_sample(
                self._memory, self._n_envs, 
                self.N_STEPS, self._sample_size)
            self._is_store_shape = False
        self._ready = True

    def _init_buffer(self, data):
        init_buffer(self._memory, pre_dims=(self._n_envs, self.N_STEPS), **data)
        self._memory['traj_ret'] = np.zeros(
            (self._n_envs, self.N_STEPS), dtype=np.float32)
        self._memory['advantage'] = np.zeros(
            (self._n_envs, self.N_STEPS), dtype=np.float32)
        print_buffer(self._memory)
        if self._inferred_sample_keys or getattr(self, '_sample_keys', None) is None:
            self._sample_keys = set(self._memory.keys()) - set(('discount', 'reward'))
            self._inferred_sample_keys = True

    def compute_advantage_return_in_memory(self, last_value=None):
        """Compute group-relative advantages for GRPO."""
        if self._adv_type == 'grpo':
            # GRPO uses group-relative advantages
            rewards = self._memory['reward']
            
            # Flatten rewards for group computation
            flat_rewards = rewards.reshape(-1)
            flat_mask = self._memory.get('life_mask', np.ones_like(flat_rewards))
            
            # Compute group advantages
            group_size = self._group_size or self._n_envs
            flat_adv, group_mean, group_std = compute_group_advantage(
                flat_rewards, group_size=group_size, 
                mask=flat_mask, epsilon=self._epsilon)
            
            # Reshape advantages back
            self._memory['advantage'] = flat_adv.reshape(rewards.shape)
            
            # Trajectory returns are just the rewards in pure GRPO
            self._memory['traj_ret'] = rewards.copy()
            
            # Store group statistics for monitoring
            self._memory['group_mean'] = group_mean
            self._memory['group_std'] = group_std
            
        elif self._adv_type == 'gae':
            # Fallback to GAE if needed (hybrid mode)
            if last_value is None:
                last_value = self._memory.pop('last_value', None)
            self._memory['advantage'], self._memory['traj_ret'] = compute_gae(
                reward=self._memory['reward'], 
                discount=self._memory['discount'],
                value=self._memory.get('value', np.zeros_like(self._memory['reward'])),
                last_value=last_value,
                gamma=self._gamma,
                gae_discount=self._gamma * self._lam,
                norm_adv=self._norm_adv == 'batch',
                mask=self._memory.get('life_mask'),
                epsilon=self._epsilon)
        else:
            raise NotImplementedError(f'Unknown advantage type: {self._adv_type}')

    def replace_memory(self, data):
        self._memory = data
        self._is_store_shape = True
        for v in self._memory.values():
            assert v.shape[0] == self._n_envs, (v.shape, self._n_envs)

    def clear_memory(self):
        self._memory = None


def create_buffer(config):
    return GRPOBuffer(config)
