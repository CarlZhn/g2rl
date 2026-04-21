import tensorflow as tf
from tensorflow.keras import layers

from core.nn.registry import register_nn
from utility.tf_distributions import Categorical, DiagGaussian


@register_nn('policy')
class GRPOPolicy(tf.Module):
    def __init__(self, config, name='grpo_policy'):
        super().__init__(name=name)
        self._config = config
        self._action_dim = config['action_dim']
        self._is_discrete = config.get('is_action_discrete', True)
        
        # Policy network layers
        units_list = config.get('units_list', [256, 256])
        activation = config.get('activation', 'tanh')
        kernel_initializer = config.get('kernel_initializer', 'orthogonal')
        
        self._layers = []
        for units in units_list:
            self._layers.append(layers.Dense(
                units, 
                activation=activation,
                kernel_initializer=kernel_initializer
            ))
        
        # Output layer for action distribution
        if self._is_discrete:
            self._logits_layer = layers.Dense(
                self._action_dim,
                kernel_initializer=config.get('logits_initializer', 'orthogonal')
            )
        else:
            self._mean_layer = layers.Dense(
                self._action_dim,
                kernel_initializer=config.get('mean_initializer', 'orthogonal')
            )
            init_std = config.get('init_std', 0.5)
            self._log_std = tf.Variable(
                tf.ones((1, self._action_dim)) * tf.math.log(init_std),
                trainable=True,
                name='log_std'
            )
    
    def __call__(self, x, evaluation=False):
        for layer in self._layers:
            x = layer(x)
        
        if self._is_discrete:
            logits = self._logits_layer(x)
            return Categorical(logits=logits)
        else:
            mean = self._mean_layer(x)
            log_std = tf.broadcast_to(self._log_std, tf.shape(mean))
            std = tf.exp(log_std)
            return DiagGaussian(mean=mean, std=std)
    
    def action(self, act_dist, evaluation=False):
        if evaluation:
            return act_dist.mode()
        else:
            return act_dist.sample()


@register_nn('value')
class GRPOValue(tf.Module):
    """Optional value head for auxiliary training or hybrid modes."""
    def __init__(self, config, name='grpo_value'):
        super().__init__(name=name)
        self._config = config
        
        units_list = config.get('units_list', [256, 256])
        activation = config.get('activation', 'tanh')
        kernel_initializer = config.get('kernel_initializer', 'orthogonal')
        
        self._layers = []
        for units in units_list:
            self._layers.append(layers.Dense(
                units, 
                activation=activation,
                kernel_initializer=kernel_initializer
            ))
        
        self._value_layer = layers.Dense(1, kernel_initializer=kernel_initializer)
    
    def __call__(self, x):
        for layer in self._layers:
            x = layer(x)
        value = self._value_layer(x)
        return tf.squeeze(value, axis=-1)


@register_nn('encoder')
class GRPOEncoder(tf.Module):
    def __init__(self, config, name='grpo_encoder'):
        super().__init__(name=name)
        self._config = config
        
        nn_id = config.get('nn_id', None)
        units_list = config.get('units_list', [])
        activation = config.get('activation', 'relu')
        
        self._layers = []
        for units in units_list:
            self._layers.append(layers.Dense(
                units, 
                activation=activation
            ))
    
    def __call__(self, x):
        for layer in self._layers:
            x = layer(x)
        return x
