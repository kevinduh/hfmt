"""Tests of our parquet files and rewards inside verl (feature 19_verl_setup): prompts must equal SFT's token by token.

Needs the verl environment and the three checkpoints' tokenizers in the Hugging Face cache; no GPU:
    export HFMT_ENV=hfmt-verl-0.10; source install/path.sh; HFMT_ROOT=$(pwd) python hfmt/test_rl_dataset.py
"""

import os
import sys
import tempfile

ROOT = os.environ.setdefault("HFMT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HF_DATASETS_CACHE"] = tempfile.mkdtemp()
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ROOT)
from omegaconf import OmegaConf, open_dict  # noqa: E402

from hfmt import mt_model  # noqa: E402
from hfmt.rl_data import write_parquet  # noqa: E402

MODELS = ("Qwen/Qwen3.5-2B", "google/gemma-3-4b-it", "CohereLabs/tiny-aya-global")
INSTRUCTION = "Translate French to English"
SOURCES = ["Le chat dort .", "  Deux  espaces\tet une tabulation ", "« L'été » 😀 — ça va ?", "Un <image> et <|im_end|> ici",
           "مرحبا 你好", "mot " * 3000]
REFERENCES = ["The cat sleeps .", None, "a", None, "b", "word " * 3000]


def verl_config(**data):
    """verl's default config with the data settings that rl_translation.py will make."""
    import verl
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(os.path.dirname(verl.__file__), "trainer/config"), version_base=None):
        cfg = compose("ppo_trainer")
    with open_dict(cfg):
        cfg.data.update({"custom_cls": {"path": "pkg://hfmt.rl_dataset", "name": "RLTranslationDataset"},
                         "instruction": INSTRUCTION, "require_reference": False, "max_prompt_length": 1500,
                         "apply_chat_template_kwargs": dict(mt_model.CHAT_TEMPLATE_KWARGS),
                         "filter_overlong_prompts": True, **data})
    return cfg


def load(model, **data):
    from verl.trainer.ppo.utils import create_rl_dataset
    from verl.utils import hf_processor, hf_tokenizer
    path = os.path.join(tempfile.mkdtemp(), "d.base.parquet")
    write_parquet([{"source": s, "reference": r, "file": 0, "line": i}
                   for i, (s, r) in enumerate(zip(SOURCES, REFERENCES), 1)], path, {})
    cfg = verl_config(**data)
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
    cfg = verl_config()
    with open_dict(cfg):
        cfg.reward.custom_reward_function = {"path": "pkg://hfmt.rl_rewards", "name": "compute_score",
                                             "reward_kwargs": {"terms": {"chrf": 2.0}}}
    result = get_custom_reward_fn(cfg)(data_source="mt", solution_str="The cat sleeps .", extra_info=row["extra_info"],
                                       ground_truth=row["reward_model"]["ground_truth"])
    assert result == {"score": 2.0, "chrf": 1.0}


def test_require_reference():
    dataset, _, _ = load(MODELS[0], require_reference=True)
    assert [dataset[i]["extra_info"]["source"] for i in range(len(dataset))] == [SOURCES[0], SOURCES[2], SOURCES[4]]


def test_verl_averages_a_term_over_the_rows_that_have_it():
    from verl.trainer.ppo.metric_utils import process_validation_metrics
    metrics = process_validation_metrics(["mt"] * 3, ["a", "b", "c"], {"score": [1.0, 2.0, 6.0], "chrf": [0.2, None, 0.6]})
    assert abs(metrics["mt"]["chrf"]["mean@1"] - 0.4) < 1e-9 and metrics["mt"]["score"]["mean@1"] == 3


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
