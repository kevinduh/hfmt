"""Tests of what we hand to verl and of our dataset and trainer classes (feature 19_verl_setup): prompts must equal SFT's
token by token. Made-up text, no GPU; W&B offline. Needs the tokenizers of MODELS in the Hugging Face cache and the verl
environment:
    export HFMT_ENV=hfmt-verl-0.10; source install/path.sh; HFMT_ROOT=$(pwd) python hfmt/test_rl_trainer.py
"""

import glob
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.environ.setdefault("HFMT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["WANDB_MODE"] = "offline"
os.environ["HF_DATASETS_CACHE"] = tempfile.mkdtemp()
sys.path[:0] = [ROOT, os.path.join(ROOT, "hfmt")]
from hfmt import mt_model  # noqa: E402
from hfmt import rl_translation as T  # noqa: E402
from hfmt.rl_data import write_parquet  # noqa: E402
from test_rl_translation import new_run, save  # noqa: E402

SECRET = "zanzibarquux"
MODELS = ("Qwen/Qwen3.5-2B", "google/gemma-3-4b-it", "CohereLabs/tiny-aya-global")
INSTRUCTION = "Translate French to English"
SOURCES = ["Le chat dort .", "  Deux  espaces\tet une tabulation ", "« L'été » 😀 — ça va ?", "Un <image> et <|im_end|> ici",
           "مرحبا 你好", "mot " * 3000]
REFERENCES = ["The cat sleeps .", None, "a", None, "b", "word " * 3000]


def load(model, *overrides):
    """The dataset as verl makes it from our config: ``(dataset, tokenizer, processor)``."""
    from verl.trainer.ppo.utils import create_rl_dataset
    from verl.utils import hf_processor, hf_tokenizer
    path = os.path.join(tempfile.mkdtemp(), "d.base.parquet")
    write_parquet([{"source": s, "reference": r, "file": 0, "line": i}
                   for i, (s, r) in enumerate(zip(SOURCES, REFERENCES), 1)], path, {})
    cfg = T.build_verl_config(*new_run("rollout.max_prompt_length=1500", *overrides), "sdpa", False)
    assert cfg.data.instruction == INSTRUCTION
    tokenizer, processor = hf_tokenizer(model), hf_processor(model)
    return create_rl_dataset([path], cfg.data, tokenizer, processor), tokenizer, processor


def test_prompt_tokens_equal_sft():
    from transformers import AutoConfig
    from verl.experimental.agent_loop.agent_loop import create_continuous_token_builder
    for model in MODELS:
        dataset, tokenizer, processor = load(model)
        assert len(dataset) == len(SOURCES) - 1, "the source of 3000 words is over max_prompt_length"
        builder = create_continuous_token_builder(tokenizer, hf_model_type=AutoConfig.from_pretrained(model).model_type,
                                                  chat_template_kwargs=mt_model.CHAT_TEMPLATE_KWARGS, processor=processor)
        sft_tokenizer = mt_model.load_tokenizer(model)
        for i, source in enumerate(SOURCES[:-1]):
            # What verl's SingleTurnAgentLoop sends to vLLM, and what inference_on_eval_data gives to the model.
            verl_ids = builder.build_initial_tokens(list(dataset[i]["raw_prompt"]), tools=None, images=None, videos=None,
                                                    audios=None, mm_inputs_out={})
            sft_ids = sft_tokenizer.apply_chat_template([mt_model.format_input_prompt(INSTRUCTION, source)], tokenize=True,
                                                        add_generation_prompt=True, return_dict=True,
                                                        **mt_model.CHAT_TEMPLATE_KWARGS)["input_ids"][0]
            assert list(verl_ids) == list(sft_ids), f"{model}, source {i}: {verl_ids} != {sft_ids}"
        print(f"  {model}: {len(dataset)} prompts equal (processor: {type(processor).__name__})")


def test_rows_reach_the_reward():
    from verl.trainer.ppo.reward import get_custom_reward_fn
    dataset, _, _ = load(MODELS[0])
    row = dataset[0]
    assert (row["data_source"], row["index"], row["extra_info"]["source"]) == ("mt", 0, SOURCES[0])
    assert row["reward_model"]["ground_truth"] == REFERENCES[0] and dataset[1]["reward_model"]["ground_truth"] is None
    cfg = T.build_verl_config(*new_run("reward=chrf", "reward.terms.chrf=2.0"), "sdpa", False)
    result = get_custom_reward_fn(cfg)(data_source="mt", solution_str="The cat sleeps .", extra_info=row["extra_info"],
                                       ground_truth=row["reward_model"]["ground_truth"])
    assert result == {"score": 2.0, "chrf": 1.0}


def test_require_reference():
    dataset, _, _ = load(MODELS[0], "require_reference=true")
    assert [dataset[i]["extra_info"]["source"] for i in range(len(dataset))] == [SOURCES[0], SOURCES[2], SOURCES[4]]


def test_verl_averages_a_term_over_the_rows_that_have_it():
    from verl.trainer.ppo.metric_utils import process_validation_metrics
    metrics = process_validation_metrics(["mt"] * 3, ["a", "b", "c"], {"score": [1.0, 2.0, 6.0], "chrf": [0.2, None, 0.6]})
    assert abs(metrics["mt"]["chrf"]["mean@1"] - 0.4) < 1e-9 and metrics["mt"]["score"]["mean@1"] == 3


def test_every_setting_reaches_verl():
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    cfg, run_dir = new_run("train.warmup_steps=3", "lora.r=4", "algo.clip_ratio=0.1", "slurm.gres=gpu:h200:1")
    c = T.build_verl_config(cfg, run_dir, "sdpa", recurrent=True)
    ar = c.actor_rollout_ref
    assert (c.trainer.total_training_steps, c.trainer.test_freq, c.trainer.save_freq, c.trainer.n_gpus_per_node) == (80, 20, 20, 1)
    assert (c.data.train_batch_size, ar.rollout.n, ar.actor.ppo_mini_batch_size) == (64, 8, 16)
    assert (ar.actor.optim.lr, ar.actor.optim.lr_warmup_steps, ar.actor.clip_ratio) == (1e-5, 3, 0.1)
    assert (ar.actor.clip_ratio_low, ar.actor.clip_ratio_high) == (0.1, 0.1) and not c.algorithm.filter_groups.enable
    assert (ar.model.lora_rank, ar.model.lora_alpha, list(ar.model.target_modules), ar.model.lora.merge) == (4, 32, ["q_proj", "v_proj"], True)
    assert ar.model.use_fused_kernels is False and ar.model.use_remove_padding is False
    assert ar.model.override_config.attn_implementation == "sdpa"
    assert (ar.rollout.prompt_length, ar.rollout.response_length) == (1024, 256)
    assert ar.actor.ppo_max_token_len_per_gpu == ar.rollout.log_prob_max_token_len_per_gpu == 4096
    assert c.data.filter_overlong_prompts and c.data.apply_chat_template_kwargs.enable_thinking is False
    assert c.reward.custom_reward_function.reward_kwargs == {"terms": {"sentence_bleu": 1.0}, "target_language": None,
                                                             "max_source_copy": None}
    assert c.trainer.v1.trainer_mode == "sync"                            # the name under which RLTrainer is registered
    assert list(c.trainer.logger) == ["console", "file"] and c.trainer.log_val_generations == 0
    validate_config(config=c, use_reference_policy=need_reference_policy(c), use_critic=need_critic(c))
    assert not need_critic(c) and not need_reference_policy(c)

    cfg, run_dir = new_run("lora=none", "algo.kl_coef=0.01")
    c = T.build_verl_config(cfg, run_dir, "flash_attention_2", recurrent=False)
    assert c.actor_rollout_ref.model.lora_rank == 0 and c.actor_rollout_ref.model.use_remove_padding is True
    assert c.actor_rollout_ref.actor.kl_loss_coef == 0.01 and need_reference_policy(c)


def policy_loss(*overrides, ratios=((1.5, 1, 1), (1.5, 1.5, 1.5))):
    """verl's own advantages and loss, with the settings from our config: one source, two translations of 1 and 3 tokens
    with the rewards 1 and 0; the update has made their tokens ``ratios`` times as likely."""
    import torch
    from verl.trainer.ppo.core_algos import get_adv_estimator_fn, get_policy_loss_fn
    from verl.utils.config import omega_conf_to_dataclass
    config = T.build_verl_config(*new_run(*overrides), "sdpa", False)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    actor.global_batch_info["loss_scale_factor"] = actor.loss_scale_factor       # as verl/workers/utils/losses.py does
    mask = torch.tensor([[1.0, 0, 0], [1, 1, 1]])
    rewards = torch.tensor([[1.0, 0, 0], [0, 0, 0]])
    advantages, _ = get_adv_estimator_fn(config.algorithm.adv_estimator)(
        token_level_rewards=rewards, response_mask=mask, index=["a", "a"],
        norm_adv_by_std_in_grpo=config.algorithm.norm_adv_by_std_in_grpo)
    loss = get_policy_loss_fn(actor.policy_loss.loss_mode)
    return loss(torch.zeros(2, 3), torch.tensor(ratios).log(), advantages, mask, actor.loss_agg_mode, actor)[0].item()


def test_each_algorithm_gives_the_loss_computed_by_hand():
    # The advantages are +-0.5; GRPO divides them by the standard deviation 0.7071, which makes +-0.7071. The loss of a
    # token is -advantage * ratio. The ratio 1.5 is clipped where the advantage is positive: to 1.2, in DAPO to 1.28.
    for overrides, expected in [
            (["algo=grpo"], 0.70711 * (-1.2 + 3 * 1.5) / 4),                      # mean over the 4 tokens
            (["algo=grpo", "algo.clip_ratio=0.1"], 0.70711 * (-1.1 + 3 * 1.5) / 4),
            (["algo=dapo"], 0.70711 * (-1.28 + 3 * 1.5) / 4),
            (["algo=drgrpo", "algo.loss_scale_factor=10"], 0.5 * (-1.2 + 3 * 1.5) / 2 / 10),      # over the 2 translations
            (["algo=rloo"], 1.0 * (-1.2 + 3 * 1.5) / 4),                          # 1 - 0 and 0 - 1: minus the other's reward
            (["algo=gspo", "algo.clip_ratio=0.2"], 0.70711 * (-1.2 + 1.5) / 2)]:  # mean of the 2 translations' means
        assert abs(policy_loss(*overrides) - expected) < 1e-5, (overrides, policy_loss(*overrides), expected)


def test_gspo_clips_a_translation_by_its_mean_ratio():
    # The second translation's ratios 0.5, 1, 1 have the geometric mean 0.7937, which is under the limit 0.8. Its advantage
    # is negative, so the limit counts: 0.8 for each token. GRPO clips only the first token, to 0.8.
    ratios = ((1.0, 1, 1), (0.5, 1, 1))
    assert abs(policy_loss("algo=gspo", "algo.clip_ratio=0.2", ratios=ratios) - 0.70711 * (-1 + 0.8) / 2) < 1e-5
    assert abs(policy_loss("algo=grpo", ratios=ratios) - 0.70711 * (-1 + 0.8 + 1 + 1) / 4) < 1e-5


def test_rloo_is_drgrpo_times_a_number():
    # Per update, whatever the ratios: n / (n - 1) = 2, times loss_scale_factor 10, over the mean length 2.
    for ratios in (((1.5, 1, 1), (1.5, 1.5, 1.5)), ((1.1, 1, 1), (0.9, 1.3, 0.7))):
        ratio = policy_loss("algo=rloo", ratios=ratios) / policy_loss("algo=drgrpo", "algo.loss_scale_factor=10", ratios=ratios)
        assert abs(ratio - 2 * 10 / 2) < 1e-4, ratio


def dapo_batch(same, *overrides, step_sources=4):
    """One step's sampling by our trainer's buffer, on a made-up queue where the translations of source number i all get
    the same reward if ``same(i)``. Returns the sources of the batch and how many were sampled."""
    from unittest import mock

    import torch
    from verl.trainer.ppo.v1 import replay_buffer

    from hfmt.rl_trainer import RLTrainer
    cfg, run_dir = new_run("algo=dapo", f"train.sources_per_step={step_sources}", "train.sources_per_update=1", *overrides)
    trainer = object.__new__(RLTrainer)
    trainer.config, trainer.run_config, trainer.trainer_mode = T.build_verl_config(cfg, run_dir, "sdpa", False), cfg, "sync"
    queue, sampled = {}, []

    def add(n):
        for i in range(len(sampled), len(sampled) + n):
            sampled.append(i)
            queue[f"u{i}"] = {"is_prompt": True, "status": "finished", "global_steps": 1}
            queue.update({f"u{i}_{k}_0": {"global_steps": 1} for k in range(8)})
        assert len(sampled) < 1000, "it samples without end"

    def rewards(keys, **_):
        numbers = [key[1:].split("_") for key in keys]
        return {"rm_scores": [torch.tensor([0.0, 0.3 if same(int(i)) else int(k) / 8]) for i, k, _ in numbers]}

    def clear(partition_id, keys):
        for key in keys:
            queue.pop(key, None)
    trainer._add_prompts_to_generate = add
    buffer = trainer._build_replay_buffer()
    buffer.poll_interval = 0
    add(step_sources)
    with mock.patch.multiple(replay_buffer.tq, kv_list=lambda: {"train": dict(queue)}, kv_batch_get=rewards, kv_clear=clear):
        batch, metrics = buffer.sample(global_steps=1, partition_id="train", batch_size=step_sources)
    return {int(key[1:].split("_")[0]) for key in batch.keys}, len(sampled), metrics


def test_dapo_replaces_sources_without_a_difference():
    assert dapo_batch(lambda i: False)[:2] == ({0, 1, 2, 3}, 4)                   # control: nothing to replace
    batch, sampled, metrics = dapo_batch(lambda i: i in (1, 2))
    assert len(batch) == 4 and not batch & {1, 2} and sampled == 8               # two new ones for each
    assert metrics["training/filter_groups/evicted_samples"] == 2


def test_dapo_stops_replacing_at_the_limit():
    batch, _, metrics = dapo_batch(lambda i: True)
    assert len(batch) == 4 and metrics["training/filter_groups/evicted_samples"] == 16      # max_replaced 4, times 4 sources
    batch, sampled, metrics = dapo_batch(lambda i: True, "algo.max_replaced=0")
    assert (batch, sampled, metrics) == ({0, 1, 2, 3}, 4, {})


def test_free_verl_block():
    cfg, run_dir = new_run()
    cfg.verl = {"actor_rollout_ref": {"actor": {"ppo_epochs": 2, "optim": {"lr": 0.5}}}}
    actor = T.build_verl_config(cfg, run_dir, "sdpa", False).actor_rollout_ref.actor
    assert (actor.ppo_epochs, actor.optim.lr, actor.optim.lr_scheduler_type) == (2, 0.5, "constant")       # applied last
    cfg.verl = {"actor_rollout_ref": {"actor": {"no_such_key": 2}}}
    try:
        T.build_verl_config(cfg, run_dir, "sdpa", False)
    except ValueError as e:
        assert "verl has no setting actor_rollout_ref.actor.no_such_key" in str(e)
    else:
        raise AssertionError("an unknown verl key was accepted")


def simulated_run(bleu_like, wandb, dev_rows=4):
    """Our trainer with verl's own methods replaced: saving makes an empty checkpoint, evaluating hands over made-up
    translations. ``bleu_like``: step -> how many of the 4 dev sentences are right."""
    from verl.trainer.ppo.v1 import PPOTrainerSync

    from hfmt.rl_trainer import RLTrainer
    cfg, run_dir = new_run(f"wandb.enabled={wandb}")
    references = [f"The {SECRET} number {i} sleeps in the garden ." for i in range(4)]
    dumped, logged = [], []

    def validate(self):
        n = bleu_like[self.global_steps]
        outputs = references[:n] + ["nothing"] * (4 - n)
        good = [float(i < n) for i in range(4)]
        self._dump_generations(["p"] * 4, outputs, references, good, {"reward": good, "sentence_bleu": good, "uid": list("abcd")},
                               self.config.trainer.validation_data_dir)
        return {"val-core/mt/reward/mean@1": n / 4}

    originals = {name: getattr(PPOTrainerSync, name) for name in ("__init__", "_validate", "_save_checkpoint", "_dump_generations")}
    PPOTrainerSync.__init__ = lambda self, config: setattr(self, "config", config)
    PPOTrainerSync._validate = validate
    PPOTrainerSync._save_checkpoint = lambda self: save(self.run_dir, self.global_steps)
    PPOTrainerSync._dump_generations = lambda self, *args: dumped.append(self.global_steps)
    try:
        trainer = RLTrainer(T.build_verl_config(cfg, run_dir, "sdpa", False))
        trainer.logger, trainer.val_dataset = SimpleNamespace(logger={}), range(dev_rows)
        most = 0
        for step in bleu_like:
            trainer.global_steps = step
            if step:
                trainer._save_checkpoint()
            metrics = trainer._validate()
            logged.append(metrics)
            print(f"console text {SECRET}")
            if "wandb" in trainer.logger.logger:
                trainer.logger.logger["wandb"].log(data=metrics, step=step)
            most = max(most, len(T.checkpoint_steps(run_dir)))
        if wandb == "true":
            trainer.logger.logger["wandb"].finish(exit_code=0)
    finally:
        for name, method in originals.items():
            setattr(PPOTrainerSync, name, method)
    return cfg, run_dir, logged, dumped, most


def test_trainer_scores_dev_and_keeps_the_best_step():
    cfg, run_dir, logged, dumped, most = simulated_run({0: 1, 20: 2, 40: 4, 60: 0, 80: 3}, "false")
    assert dumped == [0, 20, 40, 60, 80] and most == 2
    assert T.checkpoint_steps(run_dir) == [40, 80] and T.best_step(run_dir, "bleu") == 40
    assert logged[2]["eval/sp_bleu"] == 100 and logged[2]["eval/reward_sentence_bleu"] == 1 and logged[3]["eval/reward"] == 0
    assert "val-core/mt/reward/mean@1" in logged[0]                       # verl's own metrics stay
    assert not os.path.exists(f"{run_dir}/wandb")


def test_wandb_gets_numbers_and_config_only():
    _, run_dir, _, _, _ = simulated_run({0: 1, 20: 2}, "true")
    files = [f for f in glob.glob(f"{run_dir}/wandb/**", recursive=True) if os.path.isfile(f)]
    contents = {f: open(f, "rb").read() for f in files}
    assert any(f.endswith(".wandb") and b"sp_bleu" in text for f, text in contents.items()), files      # the search works
    found = [f for f, text in contents.items() if SECRET.encode() in text]
    assert not found, found
    assert not [f for f in files if f.endswith(("output.log", "wandb-metadata.json"))], files


def simulated_statuses(partition, statuses):
    """Our trainer's buffer reading these sample statuses from a made-up queue."""
    from unittest import mock

    from verl.trainer.ppo.v1 import PPOTrainerSync, replay_buffer

    from hfmt.rl_trainer import RLTrainer
    cfg, run_dir = new_run()
    trainer = object.__new__(RLTrainer)
    trainer.config, trainer.trainer_mode = T.build_verl_config(cfg, run_dir, "sdpa", False), "sync"
    trainer.run_config = cfg
    buffer = trainer._build_replay_buffer()
    assert type(buffer) is type(PPOTrainerSync._build_replay_buffer(trainer))
    queue = {partition: {f"u{i}": {"is_prompt": True, "status": s, "global_steps": 1} for i, s in enumerate(statuses)}}
    queue[partition].update({f"u{i}_0_0": {"global_steps": 1} for i, s in enumerate(statuses) if s == "finished"})
    with mock.patch.object(replay_buffer.tq, "kv_list", lambda: queue), \
            mock.patch.object(type(buffer), "_materialize_batch", lambda self, name, uids, snapshot: sorted(uids)):
        return buffer.sample(global_steps=1, partition_id=partition, batch_size=len(statuses))[0]


def test_a_failed_sample_stops_the_run():
    for partition in ("train", "val"):
        assert simulated_statuses(partition, ["finished"] * 3) == ["u0", "u1", "u2"]          # control
        try:
            simulated_statuses(partition, ["finished", "failure", "running"])
        except RuntimeError as e:
            assert f"1 source(s) failed ({partition})" in str(e)
        else:
            raise AssertionError(f"a failed sample was accepted ({partition})")


def test_a_missing_dev_sentence_stops_the_run():
    try:
        simulated_run({0: 1, 20: 2}, "false", dev_rows=5)
    except RuntimeError as e:
        assert str(e) == "only 4 of 5 dev sentences were evaluated"
    else:
        raise AssertionError("an incomplete evaluation was accepted")


def test_task_runner_uses_our_trainer():
    from verl.trainer.main_ppo import TaskRunnerV1
    from verl.trainer.ppo.v1 import get_trainer_cls

    from hfmt import rl_trainer
    parent = TaskRunnerV1.__ray_metadata__.modified_class
    original, seen = parent.run, []
    parent.run = lambda self, config: seen.append(get_trainer_cls("sync"))
    try:
        rl_trainer._RLTaskRunner.run(object.__new__(rl_trainer._RLTaskRunner), None)
    finally:
        parent.run = original
    assert seen == [rl_trainer.RLTrainer]


def test_ray_can_start_our_task_runner():
    import ray

    from hfmt.rl_trainer import RLTaskRunner
    os.environ["PYTHONPATH"] = ROOT
    ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False, _temp_dir=tempfile.mkdtemp(prefix="r", dir="/tmp"),
             log_to_driver=False)
    try:
        runner = RLTaskRunner.remote()
        assert ray.get(runner.__ray_call__.remote(lambda self: type(self).__name__), timeout=50).endswith("_RLTaskRunner")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f"PASS {name}")
        except BaseException as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
