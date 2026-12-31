"""Rewards for RL on translation (feature 19_verl_setup).

A term is a function ``(source, hypothesis, reference) -> number``, higher is better; the ones here lie between 0 and 1.
The reward is the weighted sum of the experiment's ``reward.terms``. verl calls ``compute_score`` for every sampled
translation, from several threads at once.

A row without a reference can't use the terms that need one. They are left out, and the other weights are scaled up to
the same total. GRPO compares only samples of one source, which all use the same terms, so that is fair. A term with
weight 0 is computed and logged, and doesn't count.

Two optional checks set the reward of a bad translation to 0, mainly for CometKiwi, which a model could learn to please
without translating: ``max_source_copy`` (it repeats the source) and ``target_language`` (it is in another language).
Texts under MIN_CHARACTERS are not checked: a name or a number is often the same in both languages, and too short to
tell a language from.

Your own term: ``/path/to/file.py:function`` in ``reward.terms``. It is taken to need a reference unless the file says
``function.needs_reference = False``. The file is also loaded on the login node, to check the data before launch, so
import heavy packages inside the function.

Everything returned here ends up in the metrics, and those may go to W&B: numbers only, never text (CLAUDE.md).
"""

import functools
import math
import numbers

from hfmt.rl_config import CHECKS, REWARD_TERMS
from hfmt.rl_score_server import ask

MIN_CHARACTERS = 20
MIN_PROBABILITY = 0.5       # below this, GlotLID's answer counts as "can't tell"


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


def cometkiwi(source, hypothesis, reference):
    """CometKiwi: a trained model's judgement of the translation from the source alone. An empty translation gets 0."""
    return ask("comet", [[source, hypothesis]])[0] if hypothesis else 0.0


def is_copied(source, hypothesis, reference, limit):
    """Whether the translation's chrF against the *source* is above ``limit``. Not if the reference's is too: then the
    source hardly needs translating."""
    if min(len(source), len(hypothesis)) < MIN_CHARACTERS:
        return False
    return chrf("", hypothesis, source) > limit and not (reference and chrf("", reference, source) > limit)


def is_wrong_language(hypothesis, target):
    """Whether GlotLID finds another language than ``target`` (a label such as eng_Latn) more likely than not."""
    if len(hypothesis) < MIN_CHARACTERS:
        return False
    label, probability = ask("language", [hypothesis])[0]
    return label != target and probability >= MIN_PROBABILITY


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


def weigh(terms, values, failed=False):
    """The reward from the ``values`` (label -> value) of the terms a row could use: their weighted sum, scaled up for the
    weight of the terms it couldn't. ``failed``: a check failed, so the reward is at most 0. None if no term with a
    weight has a value."""
    used = score = 0.0
    for name, weight in terms.items():
        label = name.rpartition(":")[2]
        if label in values:
            used += weight
            score += weight * values[label]
    if not used:
        return None
    score = score * sum(terms.values()) / used
    return min(score, 0.0) if failed else score


def combine(terms, source, hypothesis, reference, target_language=None, max_source_copy=None):
    """``{"score": the reward, <label>: value of each term used}`` for one translation, and 1 or 0 for each check that is
    on (1: failed). ``terms``: name -> weight."""
    source, hypothesis = source.strip(), hypothesis.strip()
    has_reference = reference is not None and bool(reference.strip())
    values = {}
    for name in terms:
        function, needs_reference, label = load_term(name)
        if needs_reference and not has_reference:
            continue
        value = function(source, hypothesis, reference.strip() if has_reference else None)
        if not isinstance(value, numbers.Real) or not math.isfinite(value):
            # The value itself isn't shown: it could be text.
            raise ValueError(f"reward term {label} returned a {type(value).__name__} that is not a finite number")
        values[label] = float(value)
    if weigh(terms, values) is None:
        raise ValueError("a row without a reference, and no reward term that works without one "
                         "(set require_reference: true)")
    reference = reference.strip() if has_reference else None
    checks = {}
    if max_source_copy is not None:
        checks["copied"] = is_copied(source, hypothesis, reference, max_source_copy)
    if target_language is not None:
        checks["wrong_language"] = is_wrong_language(hypothesis, target_language)
    assert set(checks) <= set(CHECKS)
    return {"score": weigh(terms, values, any(checks.values())), **values, **{name: float(failed) for name, failed in checks.items()}}


def compute_score(data_source, solution_str, ground_truth, extra_info=None, terms=None, target_language=None,
                  max_source_copy=None, **kwargs):
    """The function verl calls (``reward.custom_reward_function``; the arguments from ``terms`` on are its
    ``reward_kwargs``)."""
    return combine(terms, extra_info["source"], solution_str, ground_truth, target_language, max_source_copy)
