"""Everything we plug into verl: the dataset class, the trainer and the task runner (feature 19_verl_setup). Needs verl,
so nothing imports it at the top of a file that has to work without.

RLTranslationDataset (verl's ``data.custom_cls``) turns a row of hfmt/rl_data.py's parquet files into what verl expects:
the prompt from ``data.instruction`` with the function SFT uses, and the source and reference for the reward.

verl lets a recipe bring its own task runner, the Ray process that holds the trainer. Ours registers RLTrainer, a
subclass of verl's synchronous trainer, which adds five things around its methods and changes none of its training:

- after each dev decoding: corpus BLEU, chrF and TER as SFT computes them, into dev_scores.jsonl and the metrics
- W&B: the run is opened by train_common.init_wandb, as for SFT. verl's own W&B code, which can also upload prompts and
  translations, never runs: its config doesn't name W&B.
- after each save and each evaluation: only the best and the latest checkpoint stay
- a sample that failed, for example because a reward term raised an error, stops the run. verl would log it and go on
  with the others, and dev scores of different steps could then be about different sentences.
- a limit on DAPO's replacing of sources whose translations all get the same reward. verl has none, and would sample
  forever once the model gives every source only one translation.
"""

import logging
import os

import ray
from verl.trainer.main_ppo import TaskRunnerV1
from verl.trainer.ppo.v1 import PPOTrainerSync
from verl.utils.dataset.rl_dataset import RLHFDataset

from hfmt.mt_model import format_input_prompt
from hfmt.rl_config import CHECKS
from hfmt.rl_rewards import load_term
from hfmt.rl_translation import add_dev_scores, latest_step, load_run_config, prune_checkpoints, score_dev


DATA_SOURCE = "mt"      # part of verl's validation metric names; the same for every row, so that they are averaged


def to_verl_row(row, index, instruction):
    """One parquet row in verl's format."""
    return {"data_source": DATA_SOURCE,
            "prompt": format_input_prompt(instruction, row["source"]),
            "reward_model": {"style": "rule", "ground_truth": row["reference"]},
            "extra_info": {"index": index, "source": row["source"]}}


class RLTranslationDataset(RLHFDataset):
    """Reads two extra keys of verl's data config: ``instruction``, and ``require_reference`` (true: use only the rows
    that have a reference)."""

    def maybe_filter_out_long_prompts(self, dataframe=None):
        """verl calls this right after loading the files, before it needs any prompt."""
        if self.config.require_reference:
            dataframe = dataframe.filter(lambda reference: reference is not None, input_columns="reference")
            print(f"rows with a reference: {len(dataframe)}")
        dataframe = dataframe.map(to_verl_row, with_indices=True, remove_columns=dataframe.column_names,
                                  fn_kwargs={"instruction": self.config.instruction}, desc="Building prompts")
        kept = super().maybe_filter_out_long_prompts(dataframe)
        print(f"{', '.join(self.data_files)}: {len(dataframe) - len(kept)} of {len(dataframe)} prompts are longer than "
              f"{self.max_prompt_length} tokens and are left out")
        return kept


def limit_replacements(buffer, limit):
    """Let verl's buffer replace at most ``limit`` sources per step. Further ones without a difference in reward are kept;
    their advantages are 0, as in GRPO."""
    find_evictions = buffer._terminal_eviction_reasons
    replaced = {"step": None, "sources": 0}

    def find_limited(global_steps, partition_id):
        stale, same_reward, failed, counts = find_evictions(global_steps, partition_id)
        if replaced["step"] != global_steps:
            replaced.update(step=global_steps, sources=0)
        left = limit - replaced["sources"]
        if len(same_reward) > left:
            logging.warning(f"step {global_steps}: {limit} sources were replaced, the most algo.max_replaced allows; "
                            f"{len(same_reward) - left} more without a difference in reward are kept")
            same_reward = set(sorted(same_reward)[:left])
        replaced["sources"] += len(same_reward)
        return stale, same_reward, failed, counts
    buffer._terminal_eviction_reasons = find_limited


class RLTrainer(PPOTrainerSync):
    """See the module's docstring."""

    def __init__(self, config):
        self.run_dir = os.path.dirname(config.trainer.default_local_dir)
        self.run_config = load_run_config(self.run_dir)
        super().__init__(config)            # builds the buffer below, which needs run_config
        self.dev_scores = None

    def _build_replay_buffer(self):
        """The buffer that collects the finished samples. It reads their status here, in training and evaluation."""
        buffer = super()._build_replay_buffer()
        read_status = buffer._sync_metadata_from_transfer_queue

        def read_and_check_status():
            read_status()
            for partition, failed in buffer.failure_keys.items():
                if failed:
                    raise RuntimeError(f"{len(failed)} source(s) failed ({partition}), in generation or in the reward; "
                                       "the reason is above in the log, at 'Error in _run_prompt'")
        buffer._sync_metadata_from_transfer_queue = read_and_check_status
        if self.run_config.algo.name == "dapo":
            limit_replacements(buffer, self.run_config.algo.max_replaced * self.run_config.train.sources_per_step)
        return buffer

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
            checks = {name: reward_extra_infos_dict[name] for name in CHECKS if name in reward_extra_infos_dict}
            self.dev_scores = score_dev(outputs, gts, scores, terms, checks)
        super()._dump_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path)

    def _validate(self):
        self._start_wandb()
        self.dev_scores = None
        metrics = super()._validate()
        if self.dev_scores is None:
            raise RuntimeError("verl evaluated without handing over the dev translations")
        if self.dev_scores["rows"] != len(self.val_dataset):
            raise RuntimeError(f"only {self.dev_scores['rows']} of {len(self.val_dataset)} dev sentences were evaluated")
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
