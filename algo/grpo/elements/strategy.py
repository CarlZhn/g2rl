import tensorflow as tf

from core.elements.strategy import Strategy
from core.decorator import override


class GRPOStrategy(Strategy):
    @override(Strategy)
    def train(self, buffer, env_stats):
        """
        Training loop for GRPO.
        
        GRPO differs from PPO in that it uses group-relative advantages
        instead of a critic-based advantage estimation.
        """
        terms = {}
        n_epochs = self.N_EPOCHS
        n_mbs = self.N_MBS
        
        # Sample data from buffer (advantages are pre-computed by GRPOBuffer)
        buffer.sample()
        
        for epoch in range(n_epochs):
            epoch_terms = []
            
            for mb_idx in range(n_mbs):
                sample = buffer.sample()
                
                # Extract required fields
                obs = sample['obs']
                action = sample['action']
                traj_ret = sample['traj_ret']
                advantage = sample['advantage']
                logpi = sample['logpi']
                mask = sample.get('mask')
                state = sample.get('state')
                
                # Train on this mini-batch
                mb_terms = self.trainer.train(
                    obs=obs,
                    action=action,
                    traj_ret=traj_ret,
                    advantage=advantage,
                    logpi=logpi,
                    state=state,
                    mask=mask
                )
                epoch_terms.append(mb_terms)
            
            # Aggregate terms for this epoch
            for k in epoch_terms[0].keys():
                values = [t[k] for t in epoch_terms if k in t]
                if len(values) > 0:
                    terms[k] = tf.reduce_mean(values).numpy()
        
        return terms


def create_strategy(config, trainer, name='grpo'):
    return GRPOStrategy(config=config, trainer=trainer, name=name)
