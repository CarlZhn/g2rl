import tensorflow as tf

from core.elements.model import Model
from core.tf_config import build
from utility.file import source_file
import os

# register grpo-related networks 
if os.path.exists(os.path.realpath(__file__).replace('model.py', 'nn.py')):
    source_file(os.path.realpath(__file__).replace('model.py', 'nn.py'))


class GRPOModel(Model):
    def _build(self, env_stats):
        TensorSpecs = dict(
            obs=((None, *env_stats['obs_shape']), env_stats['obs_dtype'], 'obs'),
            evaluation=False,
            return_eval_stats=False,
        )
        self.action = build(self.action, TensorSpecs)

    @tf.function
    def action(self, obs, evaluation=False, return_eval_stats=False):
        x, state = self.encode(obs)
        act_dist = self.policy(x, evaluation=evaluation)
        action = self.policy.action(act_dist, evaluation)

        if evaluation:
            return action, {}, state
        else:
            logpi = act_dist.log_prob(action)
            # In pure GRPO, we don't need value estimates for sampling
            # but we keep it for compatibility and optional value head training
            if hasattr(self, 'value') and self.value is not None:
                value = self.value(x)
            else:
                value = tf.zeros_like(logpi)
            terms = {'logpi': logpi, 'value': value}

            return action, terms, state

    @tf.function
    def compute_value(self, obs, state=None, mask=None):
        if hasattr(self, 'value') and self.value is not None:
            x, state = self.encode(obs, state, mask)
            value = self.value(x)
            return value, state
        else:
            # Return zeros if no value head
            batch_size = tf.shape(obs)[0]
            return tf.zeros((batch_size,)), None

    def encode(self, x, state=None, mask=None):
        x = self.encoder(x)
        if hasattr(self, 'rnn'):
            x, state = self.rnn(x, state, mask)
            return x, state
        else:
            return x, None


def create_model(config, env_stats, name='grpo', to_build=False):
    config['policy']['action_dim'] = env_stats['action_dim']
    config['policy']['is_action_discrete'] = env_stats['is_action_discrete']

    return GRPOModel(
        config=config, 
        env_stats=env_stats, 
        name=name, 
        to_build=to_build)
