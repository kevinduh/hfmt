"""What two environments make of the same made-up sentences: prompts, training examples and labels.

For Qwen3.5, Gemma 3 and Tiny Aya, writes to the given json file (a) the rendered prompt and its token ids as our
decoding builds them, padded in a batch, and (b) input_ids and labels as TRL's SFTTrainer batches them for
training, which is where trl 1.3 and 1.20 differ. No GPU: the Trainer gets a tiny random model, and only its
data side is used. Run it in both environments and compare:

    for e in hfmt-core-tfmr-5.8 hfmt-core-tfmr-5.18; do
        PYTHONNOUSERSITE=1 PYTHONPATH=$PWD env/$e/bin/python features/18_multi_env/check_prompts.py <folder>/$e.json
    done
    cmp <folder>/hfmt-core-tfmr-5.8.json <folder>/hfmt-core-tfmr-5.18.json && echo identical
"""

import json
import sys
import tempfile

from datasets import Dataset
from transformers import LlamaConfig, LlamaForCausalLM
from trl import SFTConfig, SFTTrainer

from hfmt.mt_model import CHAT_TEMPLATE_KWARGS, format_input_prompt, load_tokenizer

CHECKPOINTS = ["Qwen/Qwen3.5-2B", "google/gemma-3-4b-it", "CohereLabs/tiny-aya-global"]
INSTRUCTION = "Translate French to English"
PAIRS = [   # made up; accents, digits, quotes, other scripts, leading/trailing space, an emoji, one long line
    ("Le chat dort sur la chaise.", "The cat sleeps on the chair."),
    ("Où est la gare ? Le train part à 18 h 45.", "Where is the station? The train leaves at 6:45 pm."),
    ("« Bonjour », dit-elle, « ça coûte 1 234,50 € ».", "\"Hello,\" she said, \"it costs €1,234.50.\""),
    (" Une ligne avec des espaces autour. ", " A line with spaces around it. "),
    ("東京とМосква sont des villes 🙂", "東京 and Москва are cities 🙂"),
    ("Une phrase assez longue pour changer le remplissage du lot, " * 8, "A sentence long enough to change padding, " * 8),
    ("Oui", "Yes"),
]


def examine(checkpoint):
    tokenizer = load_tokenizer(checkpoint)
    prompts = [format_input_prompt(INSTRUCTION, src) for src, _ in PAIRS]
    text = tokenizer.apply_chat_template(prompts, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)
    tokenizer.padding_side = tokenizer.truncation_side = "left"     # as mt_model.inference_on_eval_data
    decode = tokenizer.apply_chat_template(prompts, tokenize=True, add_generation_prompt=True, max_length=1024,
                                           truncation=True, padding=True, return_tensors="pt", return_dict=True,
                                           **CHAT_TEMPLATE_KWARGS)
    tokenizer = load_tokenizer(checkpoint)                          # as sft_translation.py gives it to the Trainer
    data = Dataset.from_dict({
        "prompt": prompts,
        "completion": [[{"content": trg, "role": "assistant"}] for _, trg in PAIRS],
        "chat_template_kwargs": [dict(CHAT_TEMPLATE_KWARGS) for _ in PAIRS]})
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=8,
                                         num_hidden_layers=1, num_attention_heads=1))
    with tempfile.TemporaryDirectory() as folder:
        args = SFTConfig(output_dir=folder, completion_only_loss=True, packing=False, report_to="none", use_cpu=True,
                         bf16=False, per_device_eval_batch_size=len(PAIRS))
        trainer = SFTTrainer(model=model, args=args, train_dataset=data, eval_dataset=data, processing_class=tokenizer)
        batch = next(iter(trainer.get_eval_dataloader()))           # not shuffled
    # Labels must be the reply alone: what the model is trained to write after the generation prompt.
    replies = [tokenizer.decode([t for t in row if t != -100]) for row in batch["labels"].tolist()]
    trained = sum((batch["labels"] != -100).sum(dim=1).tolist())
    print(f"{checkpoint}: {len(PAIRS)} prompts, {decode['input_ids'].numel()} decoding ids, "
          f"{batch['input_ids'].numel()} training ids, {trained} of them trained on; first reply: {replies[0]!r}")
    return {"prompt_text": text, "decode": {k: decode[k].tolist() for k in ("input_ids", "attention_mask")},
            "train": {k: batch[k].tolist() for k in ("input_ids", "attention_mask", "labels")}, "replies": replies,
            "special": [tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id]}


if __name__ == "__main__":
    result = {checkpoint: examine(checkpoint) for checkpoint in CHECKPOINTS}
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
