"""Tests for hfmt/rl_translation.py without verl (feature 19_verl_setup): dev scores, best step, model/, inference.
Made-up text; needs Qwen3-0.6B's tokenizer in the Hugging Face cache. In a core environment:
    HFMT_ROOT=$(pwd) python hfmt/test_rl_translation.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile

from omegaconf import OmegaConf

ROOT = os.environ.setdefault("HFMT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HFMT_DATA_ROOT"] = "/dummy/data"
sys.path.insert(0, ROOT)
from hfmt import grid, mt_model, rl_grid  # noqa: E402
from hfmt import rl_translation as T  # noqa: E402
from hfmt.rl_data import write_parquet  # noqa: E402

grid.ENVS_DIR = tempfile.mkdtemp()
for env in ("hfmt-verl-0.10", "hfmt-core-tfmr-5.18"):
    os.makedirs(os.path.join(grid.ENVS_DIR, env))
    open(os.path.join(grid.ENVS_DIR, env, ".complete"), "w").close()


def new_run(*overrides):
    """A run folder made by the launcher from the example experiment; returns (config, folder)."""
    folder = tempfile.mkdtemp()
    for name in ("base", "dev"):
        write_parquet([{"source": "x", "reference": "y", "file": 0, "line": i} for i in range(1, 101)],
                      f"{folder}/d.{name}.parquet", {})
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rl_grid.main([os.path.join(ROOT, "rl_egs/mmtc/fr-en/rl_grpo.yaml"), "checkpoint=Qwen/Qwen3-0.6B",
                      f"train_parquet={folder}/d.base.parquet", f"dev_parquet={folder}/d.dev.parquet",
                      f"output_root={folder}", "train.max_steps=80", *overrides])
    return T.load_run_config(f"{folder}/rl_grpo"), f"{folder}/rl_grpo"


def save(run_dir, step, complete=True):
    """A made-up checkpoint, in the order in which verl writes it."""
    folder = f"{run_dir}/checkpoints/global_step_{step}/actor/huggingface"
    os.makedirs(folder)
    with open(f"{folder}/model.safetensors", "w") as f:
        f.write(f"weights of step {step}")
    if complete:
        with open(f"{run_dir}/checkpoints/{T.LATEST}", "w") as f:
            f.write(str(step))


def scores(bleu):
    return {"rows": 2, "sp_bleu": bleu, "chrf": 100 - bleu, "reward": bleu / 100}


def test_score_dev():
    outputs = [" The cat\nsleeps . ", "A dog eats .", "no reference"]
    result = T.score_dev(outputs, ["The cat sleeps .", "The dog eats .", None], [0.5, 0.25, 0.0],
                         {"chrf": [0.9, 0.5, None], "none": [None, None, None]})
    expected = mt_model.score(["The cat sleeps .", "A dog eats ."], ["The cat sleeps .", "The dog eats ."])
    assert result == {"rows": 3, "rows_with_reference": 2, "reward": 0.25, "reward_chrf": 0.7, **expected}
    with_checks = T.score_dev(["a", "b"], [None, None], [1.0, 0.0], {"cometkiwi": [0.5, 0.7]}, {"copied": [1.0, 0.0]})
    assert with_checks == {"rows": 2, "rows_with_reference": 0, "reward": 0.5, "reward_cometkiwi": 0.6, "share_copied": 0.5}
    assert T.DEV_METRIC_KEYS["cometkiwi"] in with_checks
    assert T.score_dev(["a"], [None], [1.0], {}) == {"rows": 1, "rows_with_reference": 0, "reward": 1.0}


def test_best_step():
    _, run_dir = new_run()
    assert T.best_step(run_dir, "bleu") is None
    for step, bleu in ((0, 90), (20, 30), (40, 35), (60, 35), (80, 33)):    # 0 has no checkpoint; 40 and 60 are equal
        T.add_dev_scores(run_dir, step, scores(bleu))
        if step:
            save(run_dir, step)
    assert [T.best_step(run_dir, m) for m in ("bleu", "chrf", "reward")] == [40, 20, 40]
    T.add_dev_scores(run_dir, 80, scores(50))                              # evaluated again after a resume
    assert T.best_step(run_dir, "bleu") == 80


def test_only_best_and_latest_checkpoint_stay():
    _, run_dir = new_run()
    T.add_dev_scores(run_dir, 0, scores(20))
    kept = []
    for step, bleu in ((20, 30), (40, 40), (60, 10), (80, 39), (100, 41)):  # falls and recovers
        save(run_dir, step)
        T.prune_checkpoints(run_dir, "bleu")                               # after saving, before evaluating
        during = T.checkpoint_steps(run_dir)
        T.add_dev_scores(run_dir, step, scores(bleu))
        T.prune_checkpoints(run_dir, "bleu")
        kept.append((during, T.checkpoint_steps(run_dir)))
    assert kept == [([20], [20]), ([20, 40], [40]), ([40, 60], [40, 60]), ([40, 80], [40, 80]), ([40, 100], [100])], kept
    # Cut off while saving step 120: the latest complete one stays, and nothing else is touched.
    save(run_dir, 120, complete=False)
    assert T.latest_step(run_dir) == 100
    open(f"{run_dir}/checkpoints/global_step_notes", "w").close()
    T.prune_checkpoints(run_dir, "bleu")
    assert 100 in T.checkpoint_steps(run_dir) and os.path.exists(f"{run_dir}/checkpoints/global_step_notes")


def test_attempts():
    _, run_dir = new_run()
    assert T.start_attempt(run_dir) == 1
    open(f"{run_dir}/metrics-1.jsonl", "w").close()
    T.add_dev_scores(run_dir, 0, scores(20))
    save(run_dir, 20, complete=False)
    assert T.start_attempt(run_dir) == 2                                   # nothing complete: from the start
    assert T.read_dev_scores(run_dir) == {} and T.checkpoint_steps(run_dir) == []
    save(run_dir, 20)
    T.add_dev_scores(run_dir, 20, scores(30))
    T.start_attempt(run_dir)
    assert T.checkpoint_steps(run_dir) == [20] and list(T.read_dev_scores(run_dir)) == [20]


def finished(*overrides, bleu=(20, 30, 25)):
    cfg, run_dir = new_run(*overrides)
    for step, value in zip((0, 40, 80), bleu):
        T.add_dev_scores(run_dir, step, scores(value))
        if step:
            save(run_dir, step)
    T.finish_run(cfg, run_dir)
    return run_dir


def test_finish_run():
    run_dir = finished()
    assert open(f"{run_dir}/model/model.safetensors").read() == "weights of step 40"
    assert not os.path.exists(f"{run_dir}/checkpoints") and not os.path.exists(f"{run_dir}/model.partial")
    info = OmegaConf.load(f"{run_dir}/model/training_info.yaml")
    assert (info.model_global_step, info.best_metric, info.starting_checkpoint_metric, info.global_step, info.max_steps) == \
        (40, 30, 20, 80, 80)
    # The tokenizer is the starting checkpoint's own.
    a, b = (mt_model.load_tokenizer(p) for p in ("Qwen/Qwen3-0.6B", f"{run_dir}/model"))
    chat = mt_model.format_input_prompt("Translate", "Le chat dort .")
    ids = [t.apply_chat_template(chat, add_generation_prompt=True, return_dict=False, **mt_model.CHAT_TEMPLATE_KWARGS) for t in (a, b)]
    assert ids[0] == ids[1]


def test_finish_run_can_be_repeated_after_a_crash():
    cfg, run_dir = new_run()
    save(run_dir, 80)
    try:
        T.finish_run(cfg, run_dir)
    except RuntimeError as e:
        assert "no evaluated checkpoint" in str(e)
    T.add_dev_scores(run_dir, 80, scores(30))
    os.makedirs(f"{run_dir}/model.partial/old")                            # what a killed attempt leaves
    T.finish_run(cfg, run_dir)
    assert not os.path.exists(f"{run_dir}/model/old") and os.path.exists(f"{run_dir}/model/model.safetensors")


def launch_inf(run_dir, *overrides, name="rl_run_config"):
    """rl_grid's inf; returns (inf_config.yaml of inf/test, stdout)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rl_grid.main([f"{run_dir}/{name}.yaml", *overrides], kind="inf")
    return OmegaConf.load(f"{run_dir}/inf/test/inf_config.yaml"), out.getvalue()


def inf_refused(message, run_dir, *overrides, **kwargs):
    try:
        launch_inf(run_dir, *overrides, **kwargs)
    except SystemExit as e:
        assert message in str(e), f"expected {message!r} in: {e}"
        assert not os.path.exists(f"{run_dir}/inf")
        return
    raise AssertionError(f"not refused: {overrides}")


def test_inf_decodes_the_trained_model():
    for lora, mode in (("default", "lora"), ("none", "full")):
        run_dir = finished(f"lora={lora}", "rollout.max_new_tokens=99", "rollout.max_prompt_length=777")
        before = open(f"{run_dir}/rl_run_config.yaml").read()
        os.remove(f"{os.path.dirname(run_dir)}/d.base.parquet")            # inference doesn't need the training data
        cfg, printed = launch_inf(run_dir, "decode.num_beams=3")
        assert (cfg.checkpoint, cfg.model_dir, cfg.peft.mode) == (f"{run_dir}/model", None, mode)
        assert (cfg.decode.max_length, cfg.decode.max_new_tokens, cfg.decode.num_beams) == (777, 99, 3)
        assert cfg.instruction == "Translate French to English" and cfg.env.startswith("hfmt-core")      # not verl's env
        assert list(cfg.data.test.src) == ["/dummy/data/test.fr-en.fr"] and f"JOBS=({run_dir}/inf/test)" in printed
        assert not os.path.exists(f"{run_dir}/base_ckpt_inf") and not os.path.exists(f"{run_dir}/decode.yaml")
        assert open(f"{run_dir}/rl_run_config.yaml").read() == before


def test_inf_uses_the_folder_the_run_is_in_now():
    run_dir = finished()
    moved = f"{os.path.dirname(run_dir)}/complete/rl_grpo"
    os.makedirs(os.path.dirname(moved))
    os.rename(run_dir, moved)
    assert launch_inf(moved)[0].checkpoint == f"{moved}/model"


def test_inf_test_files_from_the_command_line():
    run_dir = finished()
    saved = OmegaConf.load(f"{run_dir}/rl_run_config.yaml")
    saved.data.test = None
    OmegaConf.save(saved, f"{run_dir}/rl_run_config.yaml")
    inf_refused("no test files", run_dir)
    cfg, _ = launch_inf(run_dir, "data.test.src=[/x/a.fr,/x/b.fr]", "data.test.trg=[/x/a.en,null]")
    assert list(cfg.data.test.src) == ["/x/a.fr", "/x/b.fr"] and list(cfg.data.test.trg) == ["/x/a.en", None]


def test_inf_refusals():
    _, unfinished = new_run()
    inf_refused("no trained model", unfinished)
    run_dir = finished()
    inf_refused("comma lists", run_dir, "decode.num_beams=1,5")
    inf_refused("rollout", run_dir, "rollout.max_new_tokens=5")            # an RL key, not an inference key
    os.rename(f"{run_dir}/rl_run_config.yaml", f"{run_dir}/experiment.yaml")
    inf_refused("takes a finished run's rl_run_config.yaml", run_dir, name="experiment")


def test_a_config_saved_before_group_e_still_loads():
    cfg, run_dir = new_run()
    old = OmegaConf.load(f"{run_dir}/rl_run_config.yaml")
    for key in ("comet_model", "max_source_copy", "target_language"):
        old.reward.pop(key, None)
    OmegaConf.save(old, f"{run_dir}/rl_run_config.yaml")
    assert T.needed_servers(T.load_run_config(run_dir)) == {} == T.needed_servers(cfg)


def test_recurrent_layers_are_found():
    found = {m: T.has_recurrent_layers(m) for m in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-2B", "google/gemma-3-4b-it",
                                                    "CohereLabs/tiny-aya-global")}
    assert found == {"Qwen/Qwen3-0.6B": False, "Qwen/Qwen3.5-2B": True, "google/gemma-3-4b-it": False,
                     "CohereLabs/tiny-aya-global": False}


def test_dev_scores_file_holds_numbers_only():
    _, run_dir = new_run()
    T.add_dev_scores(run_dir, 20, T.score_dev(["SECRET a"], ["SECRET b"], [0.5], {"chrf": [0.5]}))
    entry = json.loads(open(f"{run_dir}/dev_scores.jsonl").read())
    assert all(isinstance(v, (int, float)) for v in entry.values())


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
