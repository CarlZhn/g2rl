import functools

from core.elements.trainer import Trainer, create_trainer
from core.decorator import override
from core.tf_config import build
from algo.grpo.elements.utils import get_data_format


class GRPOTrainer(Trainer):
    @override(Trainer)
    def _build_train(self, env_stats):
        # Explicitly instantiate tf.function to avoid unintended retracing
        TensorSpecs = get_data_format(self.config, env_stats, self.loss.model, False)
        self.train = build(self.train, TensorSpecs)

    def raw_train(self, obs, action, traj_ret, advantage, logpi, 
                  group_rewards=None, state=None, mask=None):
        tape, loss, terms = self.loss.loss(
            obs, action, traj_ret, advantage, logpi,
            group_rewards=group_rewards, state=state, mask=mask)
        terms['grpo_norm'] = self.optimizer(tape, loss)

        return terms


create_trainer = functools.partial(create_trainer,
    name='grpo', trainer_cls=GRPOTrainer
)
