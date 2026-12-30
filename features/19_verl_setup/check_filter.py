"""Checks of the difficulty filter with the real models (feature 19, group F); numbers only. Run by check_filter.sh.

    env/hfmt-verl-0.10/bin/python features/19_verl_setup/check_filter.py prompts <base parquet> <checkpoint> <instruction>
        are the scoring's prompts, token by token, those that verl builds in training?
    env/hfmt-core-tfmr-5.18/bin/python features/19_verl_setup/check_filter.py seeds <scores A> <scores B> <option>
        do the sources that the filter picks from scores A also differ more in scores B, made with another seed?
"""

import os
import random
import statistics as st
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def result(good, text):
    print(f"{'PASSED' if good else 'FAILED'} {text}", flush=True)


def check_prompts(path, checkpoint, instruction):
    from transformers import AutoConfig
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    from hfmt.mt_model import CHAT_TEMPLATE_KWARGS, load_tokenizer
    from hfmt.rl_data import render_prompts
    from hfmt.rl_trainer import to_verl_row
    tokenizer = load_tokenizer(checkpoint)
    sources = pq.read_table(path)["source"].to_pylist()[:1000]
    builder = create_continuous_token_builder(tokenizer, hf_model_type=AutoConfig.from_pretrained(checkpoint).model_type,
                                              chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS))
    theirs = [list(builder.build_initial_tokens(to_verl_row({"source": s, "reference": None}, 0, instruction)["prompt"], tools=None))
              for s in sources]
    ours = [list(ids) for ids in render_prompts(tokenizer, instruction, sources)]
    result(ours == theirs, f"prompts equal verl's: {sum(a == b for a, b in zip(ours, theirs))} of {len(sources)}")


def check_seeds(path_a, path_b, option):
    from omegaconf import OmegaConf

    from hfmt.rl_data import pick
    a, b = ({(r["file"], r["line"]): r["reward"] for r in pq.read_table(p).to_pylist()} for p in (path_a, path_b))
    keys = sorted(a.keys() & b.keys())
    result(len(keys) == len(a) == len(b), f"both files have the same {len(keys)} sources")
    result(all(a[k] != b[k] for k in keys if st.pstdev(a[k]) > .05), "another seed gives other samples")
    spread_a, spread_b = ([st.pstdev(x[k]) for k in keys] for x in (a, b))
    mean_a, mean_b = ([st.mean(x[k]) for k in keys] for x in (a, b))
    print(f"correlation between the seeds: spread {st.correlation(spread_a, spread_b):.2f}, mean {st.correlation(mean_a, mean_b):.2f}")
    kept, _ = pick([a[k] for k in keys], OmegaConf.load(f"rl_conf/filter/{option}.yaml"))
    everything = st.mean(spread_b)
    chosen = st.mean(spread_b[i] for i in kept)
    rng = random.Random(0)
    by_chance = [st.mean(rng.sample(spread_b, len(kept))) for _ in range(2000)]
    print(f"{option}: {len(kept)} of {len(keys)} kept. Mean spread, selected and measured with seed A: "
          f"{st.mean(spread_a[i] for i in kept):.4f}; measured again with seed B: {chosen:.4f}; all sources: {everything:.4f}")
    result(chosen > max(by_chance), f"above the largest of 2,000 random picks ({max(by_chance):.4f}); {chosen / everything:.2f} times all sources")
    print(f"mean reward with seed B: kept {st.mean(mean_b[i] for i in kept):.3f}, all {st.mean(mean_b):.3f}")


if __name__ == "__main__":
    {"prompts": check_prompts, "seeds": check_seeds}[sys.argv[1]](*sys.argv[2:])
