import tensorflow as tf

from core.elements.loss import Loss
from utility.rl_loss import reduce_mean, ppo_loss, clipped_value_loss
from utility.tf_utils import explained_variance


class GRPOLossImpl(Loss):
    def _compute_value_loss(self, value, traj_ret, old_value, mask=None):
        """Compute value loss with optional clipping."""
        value_loss_type = getattr(self, '_value_loss', 'mse')
        v_clip_frac = 0
        
        if value_loss_type == 'mse':
            value_loss = 0.5 * reduce_mean((value - traj_ret)**2, mask)
        elif value_loss_type == 'clip':
            value_loss, v_clip_frac = clipped_value_loss(
                value, traj_ret, old_value, self._clip_range, 
                mask=mask)
        else:
            raise ValueError(f'Unknown value loss type: {value_loss_type}')
        
        return value_loss, v_clip_frac

    def _grpo_loss(self, log_ratio, advantages, entropy, group_rewards, mask=None):
        """
        Compute GRPO (Group Relative Policy Optimization) loss.
        
        GRPO uses group-based advantage normalization instead of a critic.
        The advantage is computed from the relative rewards within a group.
        
        Args:
            log_ratio: Log probability ratio (new_logpi - old_logpi)
            advantages: Group-normalized advantages
            entropy: Policy entropy
            group_rewards: Rewards for each sample in the group
            mask: Optional mask for padding
            
        Returns:
            policy_loss: The policy loss
            entropy: Mean entropy
            kl: Approximate KL divergence
            clip_frac: Fraction of samples that were clipped
        """
        clip_range = getattr(self, '_clip_range', 0.2)
        
        # Compute standard PPO-style loss with group advantages
        policy_loss, entropy, kl, clip_frac = ppo_loss(
            log_ratio, advantages, clip_range, entropy, mask=mask)
        
        return policy_loss, entropy, kl, clip_frac


class GRPOLoss(GRPOLossImpl):
    def loss(self, obs, action, traj_ret, advantage, logpi, 
             group_rewards=None, state=None, mask=None):
        """
        Compute GRPO loss.
        
        GRPO eliminates the need for a value function by using 
        group-relative advantages computed from multiple samples.
        
        Args:
            obs: Observations
            action: Actions taken
            traj_ret: Trajectory returns (used for monitoring)
            advantage: Pre-computed group-normalized advantages
            logpi: Log probabilities of actions under old policy
            group_rewards: Optional raw group rewards for reference
            state: RNN state (if applicable)
            mask: Mask for padding
            
        Returns:
            tape: Gradient tape
            loss: Total loss
            terms: Dictionary of training metrics
        """
        old_logpi = logpi
        terms = {}
        
        with tf.GradientTape() as tape:
            # Encode observations
            x, state = self.model.encode(obs, state, mask)
            
            # Get new policy distribution and log probabilities
            act_dist = self.policy(x)
            new_logpi = act_dist.log_prob(action)
            entropy = act_dist.entropy()
            
            # Compute policy loss using group-relative advantages
            log_ratio = new_logpi - old_logpi
            policy_loss, entropy, kl, p_clip_frac = self._grpo_loss(
                log_ratio, advantage, entropy, group_rewards, mask=mask)
            
            # Value loss is optional in GRPO (can be used for auxiliary training)
            # If value head exists, we can train it to predict returns
            if hasattr(self, 'value') and self.value is not None:
                value = self.value(x)
                value_loss, v_clip_frac = self._compute_value_loss(
                    value, traj_ret, traj_ret, mask=mask)  # No old_value in pure GRPO
                value_loss = self._value_coef * value_loss
            else:
                value_loss = 0.0
                v_clip_frac = 0.0
                value = tf.zeros_like(traj_ret)
            
            # Compute total loss
            actor_loss = (policy_loss - self._entropy_coef * entropy)
            loss = actor_loss + value_loss

        # Compute additional metrics
        ratio = tf.exp(log_ratio)
        terms.update(dict(
            value=value,
            ratio=ratio, 
            entropy=entropy, 
            kl=kl, 
            p_clip_frac=p_clip_frac,
            grpo_loss=policy_loss,
            actor_loss=actor_loss,
            v_loss=value_loss,
            explained_variance=explained_variance(traj_ret, value) if value_loss > 0 else tf.constant(0.0),
            v_clip_frac=v_clip_frac,
            group_adv_mean=tf.reduce_mean(advantage),
            group_adv_std=tf.math.reduce_std(advantage)
        ))

        return tape, loss, terms


def create_loss(config, model, name='grpo'):
    return GRPOLoss(config=config, model=model, name=name)
