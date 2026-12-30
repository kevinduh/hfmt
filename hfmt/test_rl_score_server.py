"""Tests for hfmt/rl_score_server.py (feature 19_verl_setup) with stand-in models, on made-up text. Standard library only:
    python hfmt/test_rl_score_server.py
The real models are tested on the cluster: features/19_verl_setup/check_scores.py.
"""

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hfmt import rl_score_server as S  # noqa: E402


def raises(message, function, *args):
    try:
        function(*args)
    except Exception as e:
        assert message in str(e), str(e)
        return
    raise AssertionError("did not raise")


class Running:
    """A server in this process with ``score`` as its model."""

    def __init__(self, score, name="comet"):
        self.folder = tempfile.mkdtemp()
        os.environ[S.SOCKETS] = self.folder
        self.server, self.batcher = S.serve(score, os.path.join(self.folder, f"{name}.sock"))

    def __enter__(self):
        return self.batcher

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        del os.environ[S.SOCKETS]


def lengths(pairs):
    return [len(source) * 1000 + len(hypothesis) for source, hypothesis in pairs]


def test_each_request_gets_its_own_scores():
    calls, active = [], []

    def score(pairs):
        active.append(1)
        assert len(active) == 1, "two batches at once"
        calls.append(len(pairs))
        time.sleep(0.01)
        active.pop()
        return lengths(pairs)
    requests = [[["s" * (i % 50), "h" * (j + i)] for j in range(i % 4)] for i in range(600)]
    with Running(score) as batcher, ThreadPoolExecutor(128) as pool:
        for request, result in zip(requests, pool.map(lambda r: S.ask("comet", r), requests)):
            assert result == lengths(request)
        different = {tuple(pair) for request in requests for pair in request}
        assert sum(calls) == len(different) == batcher.scored and batcher.items == sum(map(len, requests))
        assert len(calls) < 300, "requests were not batched"
        S.ask("comet", requests[7])
        assert sum(calls) == len(different), "an item seen before was scored again"
    print(f"  600 requests, {len(calls)} batches")


def test_an_error_reaches_the_caller_and_the_server_goes_on():
    def score(pairs):
        if ["bad", "pair"] in pairs:
            raise ValueError("made-up failure")
        return lengths(pairs)
    with Running(score):
        raises("the comet server failed: ValueError: made-up failure", S.ask, "comet", [["bad", "pair"]])
        assert S.ask("comet", [["a", "bc"]]) == [1002]
    with Running(lambda pairs: [1.0]):                                     # fewer results than items
        raises("the comet server failed", S.ask, "comet", [["a", "b"], ["c", "d"]])
    raises("isn't running", S.ask, "comet", [["a", "b"]])


def test_text_arrives_unchanged():
    texts = ["« L'été » 😀\n\tline two", "مرحبا 你好", '"quotes" \\ and \u2028 separators', ""]
    with Running(lambda items: items, "language"):
        assert S.ask("language", texts) == texts


STAND_IN = '''
import sys
sys.path.insert(0, {root!r})
from hfmt import rl_score_server as S
class Fake:
    test_item = "x"
    def __init__(self, model):
        if model == "broken": raise ValueError("no such model")
        assert "PYTHONPATH" not in S.os.environ and S.os.environ["PYTHONNOUSERSITE"] == "1"
    def __call__(self, items): return [len(i) for i in items]
S.Language = Fake
S.main("language", *sys.argv[1:])
'''


def stand_in():
    path = os.path.join(tempfile.mkdtemp(), "stand_in.py")
    with open(path, "w") as f:
        f.write(STAND_IN.format(root=ROOT))
    return {"language": [sys.executable, path]}


def test_servers_start_and_stop():
    os.environ["PYTHONPATH"] = "/somewhere"
    log_dir = tempfile.mkdtemp()
    with S.servers({"language": "good"}, log_dir, stand_in()):
        folder = os.environ[S.SOCKETS]
        assert os.stat(folder).st_mode & 0o077 == 0, "others can reach the socket"
        assert S.ask("language", ["abc", "SECRET"]) == [3, 6]
    log = open(f"{log_dir}/server_language.log").read()
    assert "ready" in log and "stopping: 2 items asked, 2 scored" in log and "SECRET" not in log, log
    assert not os.path.exists(folder) and S.SOCKETS not in os.environ
    raises("the language server ended while starting; see", S.servers({"language": "broken"}, log_dir, stand_in()).__enter__)
    assert "no such model" in open(f"{log_dir}/server_language.log").read()
    with S.servers({}, log_dir):
        assert S.SOCKETS not in os.environ


def test_a_server_ends_with_the_run_however_that_ends():
    script = (f"import sys, time; sys.path.insert(0, {ROOT!r}); from hfmt import rl_score_server as S\n"
              f"with S.servers({{'language': 'good'}}, {tempfile.mkdtemp()!r}, {stand_in()!r}):\n"
              "    print(S.ask('language', ['abcd']), S.os.environ[S.SOCKETS], flush=True); time.sleep(60)")
    run = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    line = run.stdout.readline()
    assert line.startswith("[4]"), line
    folder = line.split()[1]

    def server_processes():
        found = subprocess.run(["pgrep", "-f", folder], capture_output=True, text=True).stdout.split()
        return [pid for pid in found if pid != str(run.pid)]
    assert len(server_processes()) == 1
    run.send_signal(signal.SIGKILL)
    run.wait()
    for _ in range(50):
        if not server_processes():
            return
        time.sleep(0.1)
    raise AssertionError("the server outlived the run")


if __name__ == "__main__":
    threading.excepthook = lambda args: None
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
