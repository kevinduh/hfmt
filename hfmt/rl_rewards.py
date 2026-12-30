"""Rewards for RL on translation (feature 19_verl_setup).

A term is a function ``(source, hypothesis, reference) -> number``, higher is better; the ones here lie between 0 and 1.
The reward is the weighted sum of the experiment's ``reward.terms``. verl calls ``compute_score`` for every sampled
translation, from several threads at once.

A row without a reference can't use the terms that need one. They are left out, and the other weights are scaled up to
the same total. GRPO compares only samples of one source, which all use the same terms, so that is fair.

Your own term: ``/path/to/file.py:function`` in ``reward.terms``. It is taken to need a reference unless the file says
``function.needs_reference = False``. The file is also loaded on the login node, to check the data before launch, so
import heavy packages inside the function.

Everything returned here ends up in the metrics, and those may go to W&B: numbers only, never text (CLAUDE.md).
"""

import functools
import math
import numbers

from hfmt.rl_config import REWARD_TERMS


@functools.lru_cache(maxsize=None)
def _bleu():
    from sacrebleu.metrics import BLEU
    # effective_order: a sentence of fewer than 4 tokens is scored on the n-grams it can have.
    return BLEU(tokenize="flores200", effective_order=True)


@functools.lru_cache(maxsize=None)
def _chrf():
    from sacrebleu.metrics import CHRF
    return CHRF()


def sentence_bleu(source, hypothesis, reference):
    """Smoothed sentence BLEU with the tokenization of our corpus BLEU (mt_model.score's sp_bleu)."""
    return min(_bleu().sentence_score(hypothesis, [reference]).score / 100, 1.0)


def chrf(source, hypothesis, reference):
    return min(_chrf().sentence_score(hypothesis, [reference]).score / 100, 1.0)


def length_ratio(source, hypothesis, reference):
    """The shorter length divided by the longer one, in characters: 1 for the same length, near 0 for run-on output."""
    lengths = len(hypothesis), len(reference)
    return min(lengths) / max(lengths)


@functools.lru_cache(maxsize=None)
def load_term(name):
    """``(function, needs_reference, label)`` of a term. The label is its name in the metrics."""
    if name in REWARD_TERMS:
        return globals()[name], REWARD_TERMS[name], name
    import importlib.util
    path, function_name = name.rsplit(":", 1)
    spec = importlib.util.spec_from_file_location("hfmt_custom_reward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, function_name, None)):
        raise ValueError(f"reward.terms: {path} has no function {function_name}")
    function = getattr(module, function_name)
    return function, getattr(function, "needs_reference", True), function_name


def combine(terms, source, hypothesis, reference):
    """``{"score": the reward, <label>: value of each term used}`` for one translation. ``terms``: name -> weight."""
    source, hypothesis = source.strip(), hypothesis.strip()
    has_reference = reference is not None and bool(reference.strip())
    values, total, used = {}, 0.0, 0.0
    score = 0.0
    for name, weight in terms.items():
        function, needs_reference, label = load_term(name)
        total += weight
        if needs_reference and not has_reference:
            continue
        value = function(source, hypothesis, reference.strip() if has_reference else None)
        if not isinstance(value, numbers.Real) or not math.isfinite(value):
            # The value itself isn't shown: it could be text.
            raise ValueError(f"reward term {label} returned a {type(value).__name__} that is not a finite number")
        values[label] = float(value)
        used += weight
        score += weight * float(value)
    if not values:
        raise ValueError("a row without a reference, and no reward term that works without one "
                         "(set require_reference: true)")
    return {"score": score * total / used, **values}


def compute_score(data_source, solution_str, ground_truth, extra_info=None, terms=None, **kwargs):
    """The function verl calls (``reward.custom_reward_function``, with ``terms`` in its ``reward_kwargs``)."""
    return combine(terms, extra_info["source"], solution_str, ground_truth)
