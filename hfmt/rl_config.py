"""Typed Hydra config schema of the RL workflow (feature 19_verl_setup): the RL counterpart of hydra_config.py.

Registered as ``rl_base_config``; ``rl_conf/config.yaml`` lists it first. The same rules hold: types only, no default
values (those live in ``rl_conf/`` and the experiment folder), and a key that no yaml sets fails before launch.

The keys are ours, not verl's; ``rl_translation.py`` translates them. Anything of verl's that has no key here goes into
the free ``verl`` block, which is applied last. The SFT/CPT/inference code never imports this module.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import MISSING, OmegaConf

from hfmt.hydra_config import SlurmConfig, TestSet, WandbConfig

ALGORITHMS = ("grpo", "drgrpo", "dapo", "rloo", "gspo")
# The rewards of rl_rewards.py, and whether each needs a reference translation.
REWARD_TERMS = {"sentence_bleu": True, "chrf": True, "length_ratio": True, "cometkiwi": False}
CHECKS = ("copied", "wrong_language")      # names of the reward's checks in the metrics
DEV_METRICS = ("bleu", "chrf", "cometkiwi", "reward")
LR_SCHEDULERS = ("constant", "cosine")


@dataclass
class RLBitext:
    """Parallel file lists for one split. ``trg[i]`` is line-aligned with ``src[i]``, or ``null``: no references."""

    src: List[str] = MISSING
    trg: List[Optional[str]] = MISSING


@dataclass
class RLDataConfig:
    """The dataset yaml, in the format of the SFT ones. ``train`` and ``dev`` become parquet files (``launch.sh data``);
    ``test`` is decoded after training."""

    data_root: Optional[str] = None
    src: Optional[str] = None
    trg: Optional[str] = None
    train: RLBitext = MISSING
    dev: RLBitext = MISSING
    test: Optional[TestSet] = None


@dataclass
class AlgoConfig:
    """The RL algorithm: the ``algo`` group."""

    name: str = MISSING  # one of ALGORITHMS
    clip_ratio: float = MISSING  # how far one update may move a token's probability ratio from 1 (gspo: a translation's mean ratio)
    entropy_coef: float = MISSING  # weight of the entropy bonus; 0 = off
    kl_coef: float = MISSING  # weight of the KL penalty towards the starting checkpoint; 0 = off
    clip_ratio_high: Optional[float] = None  # the same as clip_ratio, for moves above 1 only; null = clip_ratio
    # drgrpo only: the loss of a translation is the sum over its tokens, divided by this fixed number.
    loss_scale_factor: Optional[int] = None
    # dapo only: a step replaces at most this many times sources_per_step sources; after that it keeps them.
    max_replaced: Optional[int] = None


@dataclass
class RewardConfig:
    """The reward: a weighted sum of terms (the ``reward`` group)."""

    # name -> weight; a name of REWARD_TERMS, or "/path/to/file.py:function". Terms that an experiment yaml lists are
    # added to those of its reward option. Weight 0: computed and logged only.
    terms: Dict[str, float] = MISSING
    comet_model: str = MISSING  # for the term cometkiwi: a reference-free COMET checkpoint
    # Checks that set a translation's reward to 0; null = off.
    max_source_copy: Optional[float] = None  # its chrF against the source, 0 to 1, is above this
    target_language: Optional[str] = None  # GlotLID finds another language than this label, e.g. eng_Latn


@dataclass
class RLLoraConfig:
    """LoRA adapter; ``lora: null`` trains all weights. verl has no LoRA dropout."""

    r: int = MISSING
    alpha: int = MISSING
    target_modules: List[str] = MISSING  # exact module names, as in peft.lora.target_modules


@dataclass
class RLTrainConfig:
    """The schedule: the ``train`` group. A step samples translations of ``sources_per_step`` sources, then updates the
    model on them in ``sources_per_step / sources_per_update`` updates."""

    max_steps: int = MISSING
    learning_rate: float = MISSING
    lr_scheduler_type: str = MISSING  # one of LR_SCHEDULERS
    warmup_steps: int = MISSING
    seed: int = MISSING
    sources_per_step: int = MISSING
    samples_per_source: int = MISSING
    sources_per_update: int = MISSING
    max_tokens_per_pass: int = MISSING  # tokens in one forward/backward pass: memory and speed, not the result
    eval_steps: int = MISSING
    save_steps: int = MISSING
    metric_for_best_model: str = MISSING  # one of DEV_METRICS, on the dev set; higher is better


@dataclass
class RolloutConfig:
    """Sampling translations with vLLM during training. Dev is decoded greedily with the same lengths."""

    temperature: float = MISSING
    top_p: float = MISSING
    max_prompt_length: int = MISSING  # tokens
    max_new_tokens: int = MISSING
    gpu_memory_utilization: float = MISSING  # vLLM's share of the GPU's memory; the trainer needs the rest


@dataclass
class ScoreConfig:
    """Scoring the training sources (``launch.sh score``): translations are sampled as in training (``rollout``) and get
    the experiment's reward."""

    samples: int = MISSING  # translations per source
    max_sources: Optional[int] = None  # a random subset of this size; null = all
    seed: int = MISSING
    name: Optional[str] = None  # of the scores file; null = run_name


@dataclass
class FilterConfig:
    """Which scored sources to keep (``launch.sh data filter=<option>``, the ``filter`` group). All values are shares."""

    keep_spread: float = MISSING  # of the scored sources: those whose samples' rewards differ most
    drop_hardest: float = MISSING  # of these: those with the lowest mean reward
    drop_easiest: float = MISSING  # of these: those with the highest mean reward


@dataclass
class RLConfig:
    """Top-level config. ``run_name`` names the run folder(s) and the W&B group."""

    run_name: str = MISSING
    env: str = MISSING
    checkpoint: str = MISSING  # full weights: a hub id, a full fine-tune's model/ or a model_merged/
    instruction: str = MISSING
    train_parquet: str = MISSING  # a file name in the experiment's folder, or an absolute path
    dev_parquet: str = MISSING  # the same; translated every eval_steps to choose the best step, never trained on
    require_reference: bool = MISSING  # true: use only the rows (training and dev) that have a reference
    output_root: Optional[str] = None  # unset: <experiment folder>/outputs
    data: RLDataConfig = field(default_factory=RLDataConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: RLTrainConfig = field(default_factory=RLTrainConfig)
    lora: Optional[RLLoraConfig] = None
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    score: Optional[ScoreConfig] = None  # always set by rl_conf/config.yaml; missing in configs saved before group F
    filter: Optional[FilterConfig] = None
    filter_name: Optional[str] = None  # of the filtered file; null = the filter option's name
    wandb: WandbConfig = field(default_factory=WandbConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    verl: Dict[str, Any] = field(default_factory=dict)  # verl's own keys, nested as in its config


def _leaf_keys(node, prefix=()):
    """Every leaf of a nested dict as a tuple of names; a dotted name counts as several."""
    for key, value in node.items():
        path = prefix + tuple(str(key).split("."))
        if isinstance(value, dict) and value:
            yield from _leaf_keys(value, path)
        else:
            yield path


def _check_verl_block(cfg) -> None:
    """Refuse the verl keys that could send prompts or translations to an outside service (CLAUDE.md), and the one that
    would replace our trainer."""
    for path in _leaf_keys(OmegaConf.to_container(cfg.verl)):
        if path == ("trainer",) or path[:2] in (("trainer", "logger"), ("trainer", "log_val_generations")) \
                or "trace" in path:
            raise ValueError(f"verl.{'.'.join(path)}: not allowed, it could send data out (use wandb.enabled for W&B)")
        if path == ("trainer", "v1") or path[:3] == ("trainer", "v1", "trainer_mode"):
            raise ValueError(f"verl.{'.'.join(path)}: not allowed, hfmt/rl_trainer.py works with verl's sync trainer only")


def _check_choice(key, value, choices) -> None:
    if value not in choices:
        raise ValueError(f"{key}={value}: must be one of {' | '.join(choices)}")


def _check_algo(cfg) -> None:
    algo = cfg.algo
    _check_choice("algo.name", algo.name, ALGORITHMS)
    for key in ("clip_ratio", "clip_ratio_high"):
        if algo[key] is not None and algo[key] <= 0:
            raise ValueError(f"algo.{key}={algo[key]}: must be above 0")
    for key, owner, least in (("loss_scale_factor", "drgrpo", 1), ("max_replaced", "dapo", 0)):
        if algo.name == owner and (algo[key] is None or algo[key] < least):
            raise ValueError(f"algo.{key}={algo[key]}: {owner} needs a number of at least {least}")
        if algo.name != owner and algo[key] is not None:
            raise ValueError(f"algo.{key}={algo[key]}: only {owner} uses it, not {algo.name}")


def _check_reward(cfg) -> None:
    if not cfg.reward.terms:
        raise ValueError("reward.terms is empty: give at least one reward term")
    labels = [name.rpartition(":")[2] for name in cfg.reward.terms]
    if len(set(labels)) < len(labels) or {"score", *CHECKS} & set(labels):
        raise ValueError(f"reward.terms: {', '.join(labels)}: each term needs a name of its own, other than "
                         f"{', '.join(('score', *CHECKS))}")
    for name, weight in cfg.reward.terms.items():
        if weight < 0:
            raise ValueError(f"reward.terms.{name}={weight}: a weight can't be negative")
        if name in REWARD_TERMS:
            continue
        path, _, function = name.rpartition(":")
        if not (path.endswith(".py") and function.isidentifier()):
            raise ValueError(f"reward.terms: unknown term {name}: use {' | '.join(REWARD_TERMS)}, or /path/to/file.py:function")
        if not (os.path.isabs(path) and os.path.isfile(path)):
            raise ValueError(f"reward.terms: {path} must be an absolute path of an existing file")
    if not any(cfg.reward.terms.values()):
        raise ValueError("reward.terms: every weight is 0")
    copy, language = cfg.reward.max_source_copy, cfg.reward.target_language
    if copy is not None and not 0 < copy < 1:
        raise ValueError(f"reward.max_source_copy={copy}: must be between 0 and 1, or null")
    if language is not None and not re.fullmatch("[a-z]{3}_[A-Z][a-z]{3}", language):
        raise ValueError(f"reward.target_language={language}: must be a GlotLID label such as eng_Latn or cmn_Hani, or null")
    if cfg.train.metric_for_best_model == "cometkiwi" and "cometkiwi" not in cfg.reward.terms:
        raise ValueError("train.metric_for_best_model=cometkiwi needs the term cometkiwi in reward.terms (weight 0 is enough)")


def _check_score_and_filter(cfg) -> None:
    score, chosen = cfg.score, cfg.filter
    if score is not None:
        if score.samples < 2:
            raise ValueError(f"score.samples={score.samples}: a spread needs at least 2")
        if score.max_sources is not None and score.max_sources < 1:
            raise ValueError(f"score.max_sources={score.max_sources}: must be at least 1, or null for all")
    for key, name in (("score.name", score.name if score else None), ("filter_name", cfg.filter_name)):
        if name is not None and not re.fullmatch(r"[\w-]+", name):
            raise ValueError(f"{key}={name}: use letters, digits, _ and - only (it becomes part of a file name)")
    if chosen is not None:
        if not 0 < chosen.keep_spread <= 1:
            raise ValueError(f"filter.keep_spread={chosen.keep_spread}: must be above 0 and at most 1")
        if chosen.drop_hardest < 0 or chosen.drop_easiest < 0 or chosen.drop_hardest + chosen.drop_easiest >= 1:
            raise ValueError("filter.drop_hardest and filter.drop_easiest are shares: 0 or more, and together below 1")


def _check_slurm(cfg) -> None:
    parts = cfg.slurm.gres.split(":")
    if len(parts) != 3 or parts[0] != "gpu":
        raise ValueError(f"slurm.gres={cfg.slurm.gres}: name the GPU type, e.g. gpu:a100:1 (without it the job could get a V100)")
    if parts[1].startswith("v100"):
        raise ValueError("slurm.gres: V100s are not supported for RL (no bf16, and little memory); use e.g. gpu:a100:1")


def check_config(cfg) -> None:
    """Rules between keys that types can't express. Raises ValueError with what to change."""
    for name, bitext in (("train", cfg.data.train), ("dev", cfg.data.dev)):
        if len(bitext.src) != len(bitext.trg):
            raise ValueError(f"data.{name}.trg has {len(bitext.trg)} entries for {len(bitext.src)} src files: "
                             "give one per src file (null = no references)")
    test = cfg.data.test
    if test is not None and test.trg is not None and len(test.trg) != len(test.src):
        raise ValueError(f"data.test.trg has {len(test.trg)} entries for {len(test.src)} src files: "
                         "give one per src file (null = no reference), or omit trg")
    _check_algo(cfg)
    _check_reward(cfg)
    if cfg.lora is not None and not cfg.lora.target_modules:
        raise ValueError("lora.target_modules is empty: list the module names to wrap, e.g. [q_proj,v_proj]")

    train = cfg.train
    _check_choice("train.lr_scheduler_type", train.lr_scheduler_type, LR_SCHEDULERS)
    _check_choice("train.metric_for_best_model", train.metric_for_best_model, DEV_METRICS)
    for key in ("max_steps", "sources_per_step", "sources_per_update", "eval_steps", "save_steps"):
        if train[key] < 1:
            raise ValueError(f"train.{key}={train[key]}: must be at least 1")
    if train.samples_per_source < 2:
        raise ValueError(f"train.samples_per_source={train.samples_per_source}: GRPO compares samples of one source, "
                         "so it needs at least 2")
    if train.sources_per_step % train.sources_per_update:
        raise ValueError(f"train.sources_per_step={train.sources_per_step} must be a multiple of "
                         f"train.sources_per_update={train.sources_per_update}")
    if train.eval_steps % train.save_steps:
        raise ValueError(f"train.eval_steps={train.eval_steps} must be a multiple of train.save_steps={train.save_steps}: "
                         "the best step is chosen among evaluated steps, so each needs a checkpoint")
    longest = cfg.rollout.max_prompt_length + cfg.rollout.max_new_tokens
    if train.max_tokens_per_pass < longest:
        raise ValueError(f"train.max_tokens_per_pass={train.max_tokens_per_pass}: one sequence can have {longest} tokens "
                         "(rollout.max_prompt_length + rollout.max_new_tokens), and it must fit")
    if cfg.rollout.temperature <= 0:
        raise ValueError("rollout.temperature must be above 0: greedy samples of one source are all the same")
    if not 0 < cfg.rollout.gpu_memory_utilization < 1:
        raise ValueError(f"rollout.gpu_memory_utilization={cfg.rollout.gpu_memory_utilization}: must be between 0 and 1")
    _check_score_and_filter(cfg)
    _check_slurm(cfg)
    _check_verl_block(cfg)


def register_configs() -> None:
    """Register the schema as ``rl_base_config`` (idempotent)."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(name="rl_base_config", node=RLConfig)
