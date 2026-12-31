"""Checks of the RL reward's scoring servers with the real models (feature 19, group E). Prints numbers only.

On a GPU node, from the repo root:
    dataset_preprocessing/steps/comet_quality/env/bin/python features/19_verl_setup/check_scores.py comet
        CometKiwi called directly against COMET's own predict, on made-up pairs; speed per batch size; memory
    env/hfmt-core-tfmr-5.18/bin/python features/19_verl_setup/check_scores.py servers <parquet with references>
        both servers through sockets, 128 requests at a time as verl sends them; then, on the parquet file's rows, how
        often the reward's checks fail for the references (should be never) and for the copied sources (should be always)
    env/hfmt-core-tfmr-5.18/bin/python features/19_verl_setup/check_scores.py spread <rollout_data_dir> <parquet> <instruction>
        how much sentence BLEU and CometKiwi vary among the samples of one source, for choosing their weights
"""

import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hfmt import rl_score_server as S  # noqa: E402

COMET = "Unbabel/wmt22-cometkiwi-da"
WHO = [("Le chat", "The cat"), ("Ma voisine", "My neighbour"), ("Le médecin", "The doctor"), ("Un enfant", "A child")]
WHAT = [("dort dans le jardin", "sleeps in the garden"), ("achète trois pommes rouges", "buys three red apples"),
        ("répare un vieux vélo", "repairs an old bicycle"), ("lit un livre sur les étoiles", "reads a book about the stars")]
WHEN = [("ce matin", "this morning"), ("depuis hier", "since yesterday"), ("avant le dîner", "before dinner")]


def made_up_pairs(n, seed=0):
    rng, pairs = random.Random(seed), []
    for i in range(n):
        parts = [(rng.choice(WHO), rng.choice(WHAT), rng.choice(WHEN)) for _ in range(rng.randint(1, 5))]
        source, target = (" ; ".join(" ".join(x[side] for x in part) for part in parts) + f" ( {i} ) ." for side in (0, 1))
        pairs.append([source, target])
    return pairs


def result(good, text):
    print(f"{'PASSED' if good else 'FAILED'} {text}", flush=True)


def check_comet():
    import torch
    model, pairs = S.Comet(COMET), made_up_pairs(512)
    model(pairs)
    ours = model(pairs)
    memory = torch.cuda.max_memory_reserved() / 2 ** 30
    for size in (16, 32, 64, 128, 256):
        S.BATCH_SIZE = size
        start = time.time()
        model(pairs)
        print(f"batch size {size:3d}: {len(pairs) / (time.time() - start):.0f} pairs per second")
    print(f"GPU memory with batch size 64: {memory:.2f} GiB, up to batch size 256: {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB")
    start = time.time()
    theirs = model.model.predict([{"src": s, "mt": t} for s, t in pairs], batch_size=64, gpus=1, progress_bar=False)["scores"]
    print(f"COMET's predict: {len(pairs) / (time.time() - start):.0f} pairs per second")
    largest = max(abs(a - b) for a, b in zip(ours, theirs))
    result(largest < 0.005, f"direct call equals predict: largest difference {largest:.5f} over {len(pairs)} pairs")
    model.model.to("cuda")
    shuffled = [[s, pairs[(i + 1) % len(pairs)][1]] for i, (s, _) in enumerate(pairs)]
    wins = sum(a > b for a, b in zip(ours, model(shuffled)))
    result(wins > 0.95 * len(pairs), f"the right translation beats another sentence's in {wins} of {len(pairs)} pairs")


def check_servers(path):
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    from hfmt import rl_rewards as R
    log_dir = tempfile.mkdtemp()
    start = time.time()
    with S.servers({"comet": COMET, "language": S.glotlid_path()}, log_dir):
        print(f"both servers ready after {time.time() - start:.0f} s")
        with ThreadPoolExecutor(128) as pool:
            pairs = made_up_pairs(512, seed=1)
            for name, items in (("comet", pairs), ("language", [t for _, t in pairs])):
                start = time.time()
                answers = list(pool.map(lambda item: S.ask(name, [item])[0], items))
                print(f"{name}: 512 single requests in {time.time() - start:.2f} s")
            result(all(a[0] == "eng_Latn" for a in answers), "GlotLID calls all made-up English sentences eng_Latn")

            rows = [r for r in pq.read_table(path, columns=["source", "reference"]).to_pylist() if r["reference"]]
            sources, references = ([r[key].strip() for r in rows] for key in ("source", "reference"))
            print(f"{len(rows)} rows with a reference; {sum(len(r) < R.MIN_CHARACTERS for r in references)} references and "
                  f"{sum(len(s) < R.MIN_CHARACTERS for s in sources)} sources are too short to check")
            for what, texts in (("references", references), ("sources", sources)):
                wrong = sum(pool.map(lambda text: R.is_wrong_language(text, "eng_Latn"), texts))
                print(f"wrong language (target eng_Latn): {wrong} of the {what}")
            overlap = sorted(R.chrf("", r, s) for s, r in zip(sources, references) if min(len(r), len(s)) >= R.MIN_CHARACTERS)
            print("overlap of reference and source (chrF, 0 to 1): " + ", ".join(
                f"{name} {overlap[int(q * (len(overlap) - 1))]:.2f}" for name, q in (("median", .5), ("95 %", .95), ("99 %", .99), ("largest", 1))))
            for limit in (0.6, 0.7, 0.8, 0.9):
                print(f"max_source_copy {limit}: {sum(o > limit for o in overlap)} references above it")
            start = time.time()
            scores = list(pool.map(lambda pair: R.cometkiwi(*pair, None), zip(sources, references)))
            print(f"CometKiwi of {len(rows)} rows in {time.time() - start:.1f} s: mean {sum(scores) / len(scores):.3f}")
            copied = list(pool.map(lambda s: R.cometkiwi(s, s, None), sources))
            print(f"CometKiwi of the sources as their own translation: mean {sum(copied) / len(copied):.3f}; "
                  f"above the reference's in {sum(c > s for c, s in zip(copied, scores))} rows")
    for name in ("comet", "language"):
        print(f"server_{name}.log: {open(f'{log_dir}/server_{name}.log').read().strip().splitlines()[-1]}")


def check_spread(folder, path, instruction):
    import glob
    import json
    import statistics as st
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    from hfmt import rl_rewards as R
    known, groups = {s.strip() for s in pq.read_table(path, columns=["source"])["source"].to_pylist()}, {}
    for file in sorted(glob.glob(f"{folder}/*.jsonl")):
        for row in map(json.loads, open(file)):
            source = row["input"].split(instruction + "\n", 1)[1].split("\nassistant\n")[0].strip()
            assert source in known, "a prompt's source is not in the parquet file"
            groups.setdefault((file, row["uid"].split("_")[0]), []).append((source, row["output"], row["gts"], row["score"]))
    samples = [sample for group in groups.values() for sample in group]
    terms = {"sentence_bleu": 0.5, "cometkiwi": 0.5}
    with S.servers({"comet": COMET, "language": S.glotlid_path()}, tempfile.mkdtemp()), ThreadPoolExecutor(64) as pool:
        scored = list(pool.map(lambda x: R.combine(terms, *x[:3], "eng_Latn", 0.8), samples))
    result(max(abs(r["score"] - x[3]) for r, x in zip(scored, samples)) < 0.01, "the recomputed rewards equal those of the run")
    size = len(samples) // len(groups)
    result(all(len(g) == size for g in groups.values()), f"{len(groups)} groups of {size} samples")
    parts = [scored[i:i + size] for i in range(0, len(scored), size)]
    for key in terms:
        spread = st.mean(st.pstdev([r[key] for r in part]) for part in parts)
        print(f"{key}: mean {st.mean(r[key] for r in scored):.3f}, mean spread within a source {spread:.4f}")
    both = [[[r[key] for r in part] for key in terms] for part in parts]
    both = [st.correlation(*x) for x in both if len(set(x[0])) > 1 and len(set(x[1])) > 1]
    print(f"correlation of the two within a source: {st.mean(both):.2f} over {len(both)} sources")
    print(f"sources whose samples are all the same: {sum(len(set(x[1] for x in g)) == 1 for g in groups.values())}")
    for key in R.CHECKS:
        print(f"{key}: {sum(r[key] for r in scored):.0f} of {len(scored)} samples")


if __name__ == "__main__":
    if sys.argv[1:] == ["comet"]:
        check_comet()
    elif len(sys.argv) == 3 and sys.argv[1] == "servers":
        check_servers(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "spread":
        check_spread(*sys.argv[2:])
    else:
        sys.exit(__doc__)
