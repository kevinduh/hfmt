"""Do Transformers and vLLM generate the same translations from a merged checkpoint in different environments?

    python check_generate.py run <hf|vllm> <checkpoint> <out.json> [attention]   # needs a GPU; attention: default sdpa
    python check_generate.py compare <control.json> <other.json>...

`run` decodes the made-up sentences below greedily: hf through hfmt's own loading and decoding functions, vllm from the same
prompt token ids. It also records which CUDA libraries the process had loaded, so that one from a cluster module
shows. check_generate.sh runs all of it as a job.
"""

import json
import logging
import os
import sys
import tempfile
from types import SimpleNamespace

INSTRUCTION = "Translate French to English"
MAX_NEW_TOKENS = 64
PAIRS = [   # made up
    ("Le chat dort sur la chaise.", "The cat is sleeping on the chair."),
    ("Où est la gare ? Le train part à 18 h 45.", "Where is the station? The train leaves at 6:45 pm."),
    ("Ma sœur a acheté trois pommes et un pain au marché.", "My sister bought three apples and a loaf of bread at the market."),
    ("Il pleut depuis ce matin, alors nous restons à la maison.", "It has been raining since this morning, so we are staying at home."),
    ("Le nouveau pont sera ouvert aux piétons en septembre.", "The new bridge will be open to pedestrians in September."),
    ("Elle apprend à jouer du piano avec son grand-père.", "She is learning to play the piano with her grandfather."),
    ("Pouvez-vous fermer la fenêtre, s'il vous plaît ?", "Can you close the window, please?"),
    ("Les enfants ont construit un château de sable sur la plage.", "The children built a sandcastle on the beach."),
]


def cuda_libraries():
    """Files of the CUDA libraries this process has loaded."""
    names = ("libcudart", "libcublas", "libcudnn", "libnccl", "libnvrtc", "libcusparse", "libcupti", "libnvJitLink")
    with open("/proc/self/maps") as maps:
        files = {line.split()[-1] for line in maps if "/" in line}
    return sorted(f for f in files if os.path.basename(f).startswith(names))


def generate_hf(checkpoint, tokenizer, prompt_ids, attention):
    import torch
    from datasets import Dataset
    from hfmt.mt_model import inference_on_eval_data, load_base_model
    cfg = SimpleNamespace(checkpoint=checkpoint, peft=SimpleNamespace(mode="lora"))   # lora: loads in bf16
    model, _ = load_base_model(cfg, "cuda")
    model.set_attn_implementation(attention)
    model.eval()
    logging.info("attention: %s", model.config._attn_implementation)
    # One sentence per batch: with padding, a batch's composition changes bf16 results slightly.
    decode = SimpleNamespace(batch_size=1, max_length=512, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False)
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        texts = inference_on_eval_data(tokenizer, model, Dataset.from_dict({"text": [s for s, _ in PAIRS]}),
                                       os.path.join(folder, "pred"), "cuda", INSTRUCTION, decode)
    return texts, model.config._attn_implementation


def generate_vllm(checkpoint, tokenizer, prompt_ids, attention):
    # In this process, not a second one: our GPUs are in exclusive-process mode, and cuda_libraries() looks at this one.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    llm = LLM(model=checkpoint, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.5, seed=0)
    params = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS)
    outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params)
    return [o.outputs[0].text.strip().replace("\n", " ") for o in outputs], "vllm"


def run(backend, checkpoint, out, attention="sdpa"):
    import torch
    import transformers
    from hfmt.mt_model import CHAT_TEMPLATE_KWARGS, format_input_prompt, load_tokenizer, score
    tokenizer = load_tokenizer(checkpoint)
    prompts = [format_input_prompt(INSTRUCTION, s) for s, _ in PAIRS]
    prompt_ids = tokenizer.apply_chat_template(prompts, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               **CHAT_TEMPLATE_KWARGS)["input_ids"]
    texts, used = {"hf": generate_hf, "vllm": generate_vllm}[backend](checkpoint, tokenizer, prompt_ids, attention)
    x = torch.ones(8, 8, device="cuda", dtype=torch.float32)
    torch.nn.functional.conv2d(x[None, None], x[None, None, :3, :3])     # makes torch load cuDNN, as in feature 15
    result = {"python": sys.prefix, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(), "attention": used,
              "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""), "cuda_libraries": cuda_libraries(),
              "scores": score(texts, [t for _, t in PAIRS]), "prompt_ids": prompt_ids, "texts": texts}
    with open(out, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "prompt_ids"}, indent=1, ensure_ascii=False))
    outside = [f for f in result["cuda_libraries"] if not f.startswith(sys.prefix)]
    print("CUDA libraries from outside the environment:", outside or "none")


def compare(control, *others):
    a = json.load(open(control))
    for path in others:
        b = json.load(open(path))
        same = sum(x == y for x, y in zip(a["texts"], b["texts"]))
        print(f"{os.path.basename(path)}: prompts {'identical' if a['prompt_ids'] == b['prompt_ids'] else 'DIFFERENT'}, "
              f"{same} of {len(PAIRS)} outputs identical, BLEU {a['scores']['sp_bleu']} -> {b['scores']['sp_bleu']}")
        for x, y in zip(a["texts"], b["texts"]):
            if x != y:
                print(f"  control: {x}\n  here:    {y}")


if __name__ == "__main__":     # vLLM starts processes that import this file again
    logging.basicConfig(level=logging.INFO)
    {"run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
