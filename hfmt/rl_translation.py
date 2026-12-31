"""RL fine-tuning of a translation model with verl (feature 19_verl_setup).

    python -m hfmt.rl_translation <run folder>          (started by rl_egs/job.sh)

Reads ``rl_run_config.yaml`` in the run folder, translates it into verl's config (``build_verl_config``, the one place
that knows verl's key names), trains, and puts the best step's weights into ``model/`` (``finish_run``). What we plug
into verl (dataset, dev scores, W&B, which checkpoints to keep) is in hfmt/rl_trainer.py.

The run folder:
    checkpoints/global_step_N/     the best and the latest step only; removed once model/ is complete
    dev/N.jsonl                    dev translations of step N, with source and reference (dataset text: stays local)
    dev_scores.jsonl               one line of scores per evaluated step; step 0 is the starting checkpoint
    server_<name>.log              logs of the reward's scoring servers (CometKiwi, language); no text
    metrics-K.jsonl                verl's training metrics of attempt K (a resumed run starts a new file)
    model/                         full weights of the best step, tokenizer, training_info.yaml
    decode.yaml                    decode the test sets with it: bash egs/launch.sh inf <run folder>/decode.yaml

Started again in a folder with checkpoints, it continues from the latest one.
"""

import glob
import json
import logging
import os
import re
import shutil
import sys

from omegaconf import OmegaConf, open_dict

from hfmt.mt_model import CHAT_TEMPLATE_KWARGS, load_tokenizer, score
from hfmt.rl_config import check_config, register_configs
from hfmt.rl_score_server import needed_servers, servers

CONFIG = "rl_run_config"
LATEST = "latest_checkpointed_iteration.txt"
DEV_METRIC_KEYS = {"bleu": "sp_bleu", "chrf": "chrf", "cometkiwi": "reward_cometkiwi", "reward": "reward"}     # config name -> key in dev_scores.jsonl


# ---- our config -> verl's ----

def has_recurrent_layers(checkpoint):
    """Whether the model has linear-attention layers (Qwen3.5), which carry a state from token to token."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(checkpoint)
    config = getattr(config, "text_config", None) or config
    return "linear_attention" in (getattr(config, "layer_types", None) or [])


def verl_settings(cfg, run_dir, attention, recurrent):
    """The verl keys that follow from our config, nested as in verl's config."""
    train, rollout, algo = cfg.train, cfg.rollout, cfg.algo
    workers = max(1, cfg.slurm.cpus // 2)
    settings = {
        "algorithm": {
            "adv_estimator": "rloo" if algo.name == "rloo" else "grpo", "norm_adv_by_std_in_grpo": algo.name != "drgrpo",
            "filter_groups": {"enable": algo.name == "dapo", "metric": "reward"},     # its limit is in rl_trainer.py
        },
        "data": {
            "train_files": [cfg.train_parquet], "val_files": [cfg.dev_parquet],
            "custom_cls": {"path": "pkg://hfmt.rl_trainer", "name": "RLTranslationDataset"},
            "instruction": cfg.instruction, "require_reference": cfg.require_reference,       # read by our class
            "apply_chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
            "train_batch_size": train.sources_per_step, "seed": train.seed, "dataloader_num_workers": 1,
            "max_prompt_length": rollout.max_prompt_length, "max_response_length": rollout.max_new_tokens,
            "filter_overlong_prompts": True,        # off in verl's config, and then a longer prompt stops the training
        },
        "actor_rollout_ref": {
            "model": {
                "path": cfg.checkpoint, "override_config": {"attn_implementation": attention},
                "use_fused_kernels": False,         # can't be compiled in hfmt-verl-0.10 (feature 19, data.md)
                # Suspected: without padding, sequences are packed into one row, and a recurrent layer would carry its
                # state from one into the next.
                "use_remove_padding": not recurrent,
            },
            "actor": {
                "ppo_mini_batch_size": train.sources_per_update, "ppo_max_token_len_per_gpu": train.max_tokens_per_pass,
                # verl's loss reads low and high, and never clip_ratio when they are set, as they are in its config.
                "clip_ratio": algo.clip_ratio, "clip_ratio_low": algo.clip_ratio,
                "clip_ratio_high": algo.clip_ratio if algo.clip_ratio_high is None else algo.clip_ratio_high,
                "policy_loss": {"loss_mode": "gspo" if algo.name == "gspo" else "vanilla"},
                "loss_agg_mode": {"drgrpo": "seq-mean-token-sum-norm", "gspo": "seq-mean-token-mean"}.get(algo.name, "token-mean"),
                "loss_scale_factor": algo.loss_scale_factor, "entropy_coeff": algo.entropy_coef,
                "use_kl_loss": algo.kl_coef > 0, "kl_loss_coef": algo.kl_coef,
                "optim": {"lr": train.learning_rate, "lr_scheduler_type": train.lr_scheduler_type,
                          "lr_warmup_steps": train.warmup_steps},
                # fp32 also with LoRA: verl gives a new adapter the base model's type, and bf16 loses small updates.
                "fsdp_config": {"model_dtype": "fp32", "seed": train.seed},
                "checkpoint": {"save_contents": ["model", "optimizer", "extra", "hf_model"],
                               "load_contents": ["model", "optimizer", "extra"]},
            },
            "rollout": {
                "name": "vllm", "n": train.samples_per_source, "temperature": rollout.temperature, "top_p": rollout.top_p,
                "gpu_memory_utilization": rollout.gpu_memory_utilization, "tensor_model_parallel_size": 1,
                "seed": train.seed, "agent": {"num_workers": workers},
                "val_kwargs": {"n": 1, "do_sample": False},
            },
        },
        "reward": {
            "num_workers": workers,
            "custom_reward_function": {"path": "pkg://hfmt.rl_rewards", "name": "compute_score",
                                       "reward_kwargs": {"terms": dict(cfg.reward.terms), "target_language": cfg.reward.target_language,
                                                         "max_source_copy": cfg.reward.max_source_copy}},
        },
        "trainer": {
            "v1": {"trainer_mode": "sync"},         # the one that rl_trainer.py replaces with ours
            # Never "wandb" here: rl_trainer.py opens the W&B run itself, with our privacy settings.
            "logger": ["console", "file"], "log_val_generations": 0,
            "project_name": cfg.wandb.project, "experiment_name": os.path.basename(run_dir),
            "n_gpus_per_node": int(cfg.slurm.gres.split(":")[2]), "nnodes": 1,
            # An epoch has at least one step, so max_steps is what ends the training.
            "total_training_steps": train.max_steps, "total_epochs": train.max_steps + 1,
            "val_before_train": True, "test_freq": train.eval_steps, "save_freq": train.save_steps,
            "validation_data_dir": os.path.join(run_dir, "dev"),
            "default_local_dir": os.path.join(run_dir, "checkpoints"), "resume_mode": "auto",
        },
        # A number for Ray's bookkeeping, not a limit: verl reserves up to 10 CPUs at once and would wait forever for them.
        "ray_kwargs": {"ray_init": {"num_cpus": max(32, cfg.slurm.cpus)}},
    }
    if cfg.lora is not None:
        settings["actor_rollout_ref"]["model"].update({
            "lora_rank": cfg.lora.r, "lora_alpha": cfg.lora.alpha, "target_modules": list(cfg.lora.target_modules),
            "lora": {"merge": True}})
    return settings


# Keys that verl's config doesn't list, so they have to be added: our dataset class's, and free-form blocks.
NEW_KEYS = {"data.instruction", "data.require_reference", "data.apply_chat_template_kwargs",
            "actor_rollout_ref.model.override_config.attn_implementation", "reward.custom_reward_function.reward_kwargs"}


def _apply(config, settings, prefix=""):
    """Set nested values in verl's config. An unknown key is an error: verl may have renamed it."""
    for key, value in settings.items():
        path = f"{prefix}{key}"
        if path in NEW_KEYS:
            with open_dict(config):
                OmegaConf.update(config, path, value, merge=False, force_add=True)
        elif OmegaConf.select(config, path, default="<none>") == "<none>" and path not in _leaves(config, prefix):
            raise ValueError(f"verl has no setting {path}")
        elif isinstance(value, dict) and OmegaConf.is_dict(OmegaConf.select(config, path)):
            _apply(config, value, path + ".")
        else:
            OmegaConf.update(config, path, value, merge=False)


def _leaves(config, prefix):
    """The key paths directly below ``prefix``, also those whose value is null or unresolvable."""
    node = OmegaConf.select(config, prefix.rstrip(".")) if prefix else config
    return {f"{prefix}{key}" for key in node} if OmegaConf.is_dict(node) else set()


def build_verl_config(cfg, run_dir, attention, recurrent):
    """verl's default config with our settings, then the experiment's free ``verl`` block on top."""
    import verl
    from hydra import compose, initialize_config_dir
    folder = os.path.join(os.path.dirname(verl.__file__), "trainer", "config")
    with initialize_config_dir(config_dir=folder, version_base=None):
        config = compose("ppo_trainer")
    _apply(config, verl_settings(cfg, run_dir, attention, recurrent))
    _apply(config, OmegaConf.to_container(cfg.verl))
    return config


# ---- dev scores and checkpoints ----

def score_dev(outputs, references, rewards, terms, checks=None):
    """Scores of one dev decoding: corpus BLEU, chrF and TER as for SFT (mt_model.score) over the rows with a reference,
    the mean reward, the mean of each reward term over the rows that have it, and the share of rows that failed each
    check. Numbers only."""
    clean = [output.strip().replace("\n", " ") for output in outputs]
    pairs = [(o, r) for o, r in zip(clean, references) if r is not None and r.strip()]
    scores = {"rows": len(clean), "rows_with_reference": len(pairs), "reward": sum(rewards) / len(rewards)}
    if pairs:
        scores.update(score([o for o, _ in pairs], [r for _, r in pairs]))
    for name, values in terms.items():
        values = [v for v in values if v is not None]
        if values:
            scores[f"reward_{name}"] = sum(values) / len(values)
    scores.update({f"share_{name}": sum(values) / len(values) for name, values in (checks or {}).items()})
    return scores


def read_dev_scores(run_dir):
    """step -> scores, from dev_scores.jsonl. A step evaluated twice (again after a resume) counts with its last line."""
    path = os.path.join(run_dir, "dev_scores.jsonl")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return {entry["step"]: entry for entry in map(json.loads, f)}


def add_dev_scores(run_dir, step, scores):
    with open(os.path.join(run_dir, "dev_scores.jsonl"), "a") as f:
        f.write(json.dumps({"step": step, **scores}) + "\n")


def checkpoint_steps(run_dir):
    """The steps that have a checkpoint folder."""
    names = glob.glob(os.path.join(run_dir, "checkpoints", "global_step_*"))
    return sorted(int(m.group(1)) for m in (re.fullmatch(r".*/global_step_(\d+)", n) for n in names) if m)


def latest_step(run_dir):
    """The latest complete checkpoint (verl writes this file after everything else), or None."""
    path = os.path.join(run_dir, "checkpoints", LATEST)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return int(f.read())


def best_step(run_dir, metric):
    """The step with the highest dev score among those that have a checkpoint; the earlier one if equal. None if there
    is none yet."""
    key, scores = DEV_METRIC_KEYS[metric], read_dev_scores(run_dir)
    steps = [step for step in checkpoint_steps(run_dir) if step in scores]
    return max(steps, key=lambda step: (scores[step][key], -step)) if steps else None


def prune_checkpoints(run_dir, metric):
    """Delete all checkpoints but the best and the latest complete one."""
    latest = latest_step(run_dir)
    if latest is None:
        return
    keep = {latest, best_step(run_dir, metric)}
    for step in checkpoint_steps(run_dir):
        if step not in keep:
            shutil.rmtree(os.path.join(run_dir, "checkpoints", f"global_step_{step}"))


# ---- before and after training ----

def start_attempt(run_dir):
    """Prepare the folder for a new or a continued run. Returns the number of this attempt."""
    if latest_step(run_dir) is None:                 # from the start: scores of an attempt that saved nothing don't count
        for path in (os.path.join(run_dir, "dev_scores.jsonl"), os.path.join(run_dir, "checkpoints")):
            if os.path.isdir(path):
                shutil.rmtree(path)
            elif os.path.exists(path):
                os.remove(path)
    return len(glob.glob(os.path.join(run_dir, "metrics-*.jsonl"))) + 1


def training_info(cfg, run_dir, step):
    """What ``model/`` is, with the names of SFT's training_info.yaml where they mean the same."""
    scores, key = read_dev_scores(run_dir), DEV_METRIC_KEYS[cfg.train.metric_for_best_model]
    return {"model_global_step": step, "metric_for_best_model": cfg.train.metric_for_best_model,
            "best_metric": scores[step][key], "best_global_step": step,
            "global_step": latest_step(run_dir), "max_steps": cfg.train.max_steps,
            "starting_checkpoint": cfg.checkpoint, "starting_checkpoint_metric": scores.get(0, {}).get(key),
            "dev_scores": {k: v for k, v in scores[step].items() if k != "step"}}


def decode_experiment(cfg, run_dir):
    """An experiment for ``egs/launch.sh inf`` that decodes the test sets with ``model/``, as SFT's are decoded."""
    data = {"train": {"src": [], "trg": []}, "dev": {"src": [], "trg": []},          # inference doesn't read these
            "test": OmegaConf.to_container(cfg.data.test)}
    return {"defaults": ["config", {"override peft": "full_finetune" if cfg.lora is None else "lora_default"}, "_self_"],
            "run_name": os.path.basename(run_dir), "output_root": os.path.dirname(run_dir),
            "checkpoint": os.path.join(run_dir, "model"), "instruction": cfg.instruction, "data": data,
            "decode": {"max_length": cfg.rollout.max_prompt_length, "max_new_tokens": cfg.rollout.max_new_tokens}}


def finish_run(cfg, run_dir):
    """Copy the best step's weights to ``model/``, then remove the checkpoints. ``model/`` gets its name only once it is
    complete, so a job that dies here can simply be started again."""
    step = best_step(run_dir, cfg.train.metric_for_best_model)
    if step is None:
        raise RuntimeError(f"no evaluated checkpoint in {run_dir}/checkpoints")
    info = training_info(cfg, run_dir, step)
    source = os.path.join(run_dir, "checkpoints", f"global_step_{step}", "actor", "huggingface")
    if not glob.glob(os.path.join(source, "*.safetensors")):
        raise RuntimeError(f"no weights in {source}")
    partial, model_dir = os.path.join(run_dir, "model.partial"), os.path.join(run_dir, "model")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(source, partial)
    load_tokenizer(cfg.checkpoint).save_pretrained(partial)      # as merge_model.py: the starting checkpoint's own
    with open(os.path.join(partial, "training_info.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(info)))
    if cfg.data.test is not None and cfg.data.test.src:
        with open(os.path.join(run_dir, "decode.yaml"), "w") as f:
            f.write("# Decodes the test sets with this run's model/:  bash egs/launch.sh inf <this file>\n"
                    + OmegaConf.to_yaml(OmegaConf.create(decode_experiment(cfg, run_dir))))
    os.rename(partial, model_dir)
    shutil.rmtree(os.path.join(run_dir, "checkpoints"))
    start = info["starting_checkpoint_metric"]
    logging.info(f"model/ is step {step}: dev {info['metric_for_best_model']} {info['best_metric']} (before RL: {start})")
    if start is not None and info["best_metric"] <= start:
        logging.warning("RL did not improve on the starting checkpoint")


def load_run_config(run_dir):
    from hydra import compose, initialize_config_dir
    register_configs()
    with initialize_config_dir(config_dir=run_dir, version_base=None):
        cfg = compose(CONFIG)
    check_config(cfg)
    return cfg


def main(run_dir):
    import importlib.util
    run_dir = os.path.abspath(run_dir)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(run_dir, "rl_translation.log"))])
    cfg = load_run_config(run_dir)
    if os.path.isdir(os.path.join(run_dir, "model")):
        sys.exit(f"rl_translation: {run_dir}/model exists: this run is finished")
    logging.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    attempt = start_attempt(run_dir)
    os.environ["VERL_FILE_LOGGER_PATH"] = os.path.join(run_dir, f"metrics-{attempt}.jsonl")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    attention = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    recurrent = has_recurrent_layers(cfg.checkpoint)
    logging.info(f"attempt {attempt}, from step {latest_step(run_dir) or 0}; attention {attention}, "
                 f"{'padded batches (recurrent layers)' if recurrent else 'packed batches'}")

    if latest_step(run_dir) == cfg.train.max_steps and cfg.train.max_steps in read_dev_scores(run_dir):
        logging.info("Training was complete; only model/ was missing")
    else:
        from hfmt.rl_trainer import train
        with servers(needed_servers(cfg), run_dir):
            train(build_verl_config(cfg, run_dir, attention, recurrent))
    finish_run(cfg, run_dir)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m hfmt.rl_translation <run folder>")
    main(sys.argv[1])
