"""verl's trainer with our dev scores, W&B run and checkpoint choice (feature 19_verl_setup). Needs verl.

verl lets a recipe bring its own task runner, the Ray process that holds the trainer. Ours registers a subclass of
verl's synchronous trainer, which adds three things around its methods and changes none of its training:

- after each dev decoding: corpus BLEU, chrF and TER as SFT computes them, into dev_scores.jsonl and the metrics
- W&B: the run is opened by train_common.init_wandb, as for SFT. verl's own W&B code, which can also upload prompts and
  translations, never runs: its config doesn't name W&B.
- after each save and each evaluation: only the best and the latest checkpoint stay
"""

import os

import ray
from verl.trainer.main_ppo import TaskRunnerV1
from verl.trainer.ppo.v1 import PPOTrainerSync

from hfmt.rl_rewards import load_term
from hfmt.rl_translation import add_dev_scores, latest_step, load_run_config, prune_checkpoints, score_dev


class RLTrainer(PPOTrainerSync):
    """See the module's docstring."""

    def __init__(self, config):
        super().__init__(config)
        self.run_dir = os.path.dirname(config.trainer.default_local_dir)
        self.run_config = load_run_config(self.run_dir)
        self.dev_scores = None

    def _start_wandb(self):
        """Add our W&B run to verl's loggers. Called from the first evaluation, which comes before any logging."""
        if self.run_config.wandb.enabled and "wandb" not in self.logger.logger:
            import wandb

            from hfmt.train_common import init_wandb
            init_wandb(self.run_config, self.run_dir, resume=latest_step(self.run_dir) is not None)
            self.logger.logger["wandb"] = wandb

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """verl hands over all dev translations here, on their way to dev/<step>.jsonl."""
        if dump_path == self.config.trainer.validation_data_dir:
            labels = [load_term(name)[2] for name in self.run_config.reward.terms]
            terms = {label: reward_extra_infos_dict[label] for label in labels if label in reward_extra_infos_dict}
            self.dev_scores = score_dev(outputs, gts, scores, terms)
        super()._dump_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path)

    def _validate(self):
        self._start_wandb()
        self.dev_scores = None
        metrics = super()._validate()
        if self.dev_scores is None:
            raise RuntimeError("verl evaluated without handing over the dev translations")
        add_dev_scores(self.run_dir, self.global_steps, self.dev_scores)
        prune_checkpoints(self.run_dir, self.run_config.train.metric_for_best_model)
        return {**metrics, **{f"eval/{name}": value for name, value in self.dev_scores.items()}}

    def _save_checkpoint(self):
        super()._save_checkpoint()
        prune_checkpoints(self.run_dir, self.run_config.train.metric_for_best_model)


class _RLTaskRunner(TaskRunnerV1.__ray_metadata__.modified_class):
    """verl's task runner, with our trainer in place of its synchronous one."""

    def run(self, config):
        from verl.trainer.ppo.v1 import trainer_base
        trainer_base.TRAINER_REGISTRY["sync"] = RLTrainer
        return super().run(config)


RLTaskRunner = ray.remote(_RLTaskRunner)


def train(config):
    """What verl's main_ppo does with a config, with our task runner."""
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    run_ppo(config, task_runner_class=RLTaskRunner)
    ray.shutdown()
