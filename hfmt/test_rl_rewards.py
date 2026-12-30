"""Tests for hfmt/rl_rewards.py (feature 19_verl_setup), on made-up text. Needs sacrebleu with its flores200 tokenizer:
    HFMT_ROOT=$(pwd) python hfmt/test_rl_rewards.py
"""

import math
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.setdefault("HFMT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from hfmt import rl_rewards as R  # noqa: E402


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def custom(body):
    """A reward file; returns its path."""
    path = os.path.join(tempfile.mkdtemp(), "mine.py")
    with open(path, "w") as f:
        f.write(body)
    return path


def raises(message, function, *args):
    try:
        function(*args)
    except Exception as e:
        assert message in str(e), str(e)
        return str(e)
    raise AssertionError("did not raise")


def bleu_by_hand(hypothesis, reference):
    """Sentence BLEU from its definition: n-gram precisions up to 4 (as far as the hypothesis has n-grams), each zero
    count replaced by 1/2, 1/4, ... of a match, and the brevity penalty."""
    tokens = [R._bleu().tokenizer(t).split() for t in (hypothesis, reference)]
    logs, smooth = [], 1.0
    for n in range(1, 5):
        h, r = (Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1)) for t in tokens)
        if not h:
            break
        match = sum((h & r).values())
        if match == 0:
            smooth *= 2
            match = 1 / smooth
        logs.append(math.log(match / sum(h.values())))
    brevity = min(0.0, 1 - len(tokens[1]) / len(tokens[0]))
    return math.exp(brevity + sum(logs) / len(logs))


def test_sentence_bleu():
    assert R.sentence_bleu("", "The cat sleeps in the garden .", "The cat sleeps in the garden .") == 1
    assert R.sentence_bleu("", "Yes", "Yes") == 1                          # shorter than 4 tokens
    assert R.sentence_bleu("", "", "The cat sleeps .") == 0
    for hypothesis, reference in [("The cat sleeps in the house today .", "The cat sleeps in the garden ."),
                                  ("The cat sleeps", "The cat sleeps in the garden ."),
                                  ("A dog eats near the garden .", "The cat sleeps in the garden .")]:
        expected = bleu_by_hand(hypothesis, reference)
        assert 0 < expected < 1 and close(R.sentence_bleu("", hypothesis, reference), expected), (hypothesis, expected)


def test_chrf_and_length():
    # "ab" and "ac": of the 1-grams half match, of the 2-grams none, so precision, recall and F are (1/2 + 0) / 2.
    assert close(R.chrf("", "ab", "ac"), 0.25)
    assert R.chrf("", "The cat .", "The cat .") == 1 and R.chrf("", "", "The cat .") == 0
    assert (R.length_ratio("", "abcd", "ab"), R.length_ratio("", "ab", "abcd"), R.length_ratio("", "", "ab")) == (0.5, 0.5, 0)


def test_weights_with_and_without_a_reference():
    path = custom("def fluency(source, hypothesis, reference):\n    assert source == 'src'\n    return 0.8\n"
                  "fluency.needs_reference = False\n")
    terms = {"chrf": 1.0, f"{path}:fluency": 3.0}
    result = R.combine(terms, " src\n", " ab\n", "ac")
    assert result == {"score": result["score"], "chrf": 0.25, "fluency": 0.8} and close(result["score"], 0.25 + 3 * 0.8)
    for reference in (None, "", "  "):
        result = R.combine(terms, "src", "ab", reference)
        assert result == {"score": result["score"], "fluency": 0.8} and close(result["score"], 4 * 0.8)
    raises("require_reference", R.combine, {"chrf": 1.0}, "src", "ab", None)


def test_custom_terms():
    path = custom("def text(s, h, r):\n    return 'SECRET ' + h\ndef nan(s, h, r):\n    return float('nan')\n"
                  "def fine(s, h, r):\n    import numpy\n    return numpy.float32(0.5)\nnumber = 3\n")
    message = raises("not a finite number", R.combine, {f"{path}:text": 1.0}, "s", "h", "r")
    assert "SECRET" not in message                                       # errors go to the log, not the text
    raises("not a finite number", R.combine, {f"{path}:nan": 1.0}, "s", "h", "r")
    raises("has no function number", R.combine, {f"{path}:number": 1.0}, "s", "h", "r")
    assert R.combine({f"{path}:fine": 2.0}, "s", "h", "r") == {"score": 1.0, "fine": 0.5}
    assert R.load_term(f"{path}:fine")[1] is True                         # needs a reference unless it says otherwise


def test_verl_calls_it_from_several_threads():
    terms = {"sentence_bleu": 0.5, "chrf": 0.5}
    pairs = [(f"The cat number {i} sleeps in the garden .", f"The cat number {i % 7} waits in the garden .") for i in range(200)]
    call = lambda pair: R.compute_score("mt", pair[0], pair[1], {"source": "s", "index": 0}, terms=terms)
    alone = [call(p) for p in pairs]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(call, pairs)) == alone
    assert all(isinstance(v, float) for result in alone for v in result.values())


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
