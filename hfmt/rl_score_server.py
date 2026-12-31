"""Scoring servers for the RL reward (feature 19_verl_setup): CometKiwi on the GPU, language identification on the CPU.

Both need packages that can't be in verl's environment, so each runs as a process of its own, in an environment of
dataset_preprocessing/. rl_translation.py starts the ones the reward needs (``servers``) and stops them at the end;
rl_rewards.py asks them (``ask``). Only the standard library is imported at the top, since three environments load this file.

A request is one line of JSON over a Unix socket in the job's temporary folder: a list of items, a [source, hypothesis]
pair or a text. The answer is ``{"results": [...]}`` or ``{"error": "..."}``. Requests that arrive while a batch is being
scored are scored together in the next one, and an item seen before is answered from memory. No text is logged.

    <that environment's python> hfmt/rl_score_server.py <comet|language> <socket> <model>
"""

import contextlib
import json
import os
import queue
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = {"comet": "dataset_preprocessing/steps/comet_quality/env", "language": "dataset_preprocessing/core/env"}
SOCKETS = "HFMT_SCORE_SOCKETS"      # environment variable: the folder with <name>.sock; verl's processes inherit it
BATCH_SIZE = 64
MEMORY = 200_000                    # answers kept; then all are forgotten
TIMEOUT = 120                       # seconds to wait for an answer
# GlotLID v4. The language_id step pins an older revision of the same file, which the authors have since removed.
GLOTLID = ("cis-lmu/glotlid", "239893c93463dda1119e118891efe60ccf0062bf", "model_v4.bin")


# ---- the models: item list -> result list ----

class Comet:
    """A reference-free COMET checkpoint in 16-bit floats. Calls the model as COMET's ``predict`` does, without the
    Lightning trainer that ``predict`` sets up every time."""

    test_item = ["Le chat dort .", "The cat sleeps ."]

    def __init__(self, name):
        import torch
        from comet import download_model, load_from_checkpoint
        self.torch, self.model = torch, load_from_checkpoint(download_model(name)).eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        if self.device == "cuda":
            self.model.half()

    def __call__(self, pairs):
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))      # less padding
        scores = [None] * len(pairs)
        for start in range(0, len(order), BATCH_SIZE):
            part = order[start:start + BATCH_SIZE]
            batch = self.model.prepare_for_inference([{"src": pairs[i][0], "mt": pairs[i][1]} for i in part])
            batch = tuple({k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()} for inputs in batch)
            with self.torch.inference_mode():
                values = self.model.predict_step(batch)["scores"].float().tolist()
            for i, value in zip(part, values):
                scores[i] = value
        return scores


class Language:
    """GlotLID: ``[label, probability]`` of the most likely language of a text, e.g. ``["eng_Latn", 0.99]``."""

    test_item = "The cat sleeps in the garden ."

    def __init__(self, path):
        import fasttext
        self.model = fasttext.load_model(path)

    def __call__(self, texts):
        labels, probabilities = self.model.predict([" ".join(text.split()) for text in texts], k=1)
        return [[str(l[0]).removeprefix("__label__"), min(float(p[0]), 1.0)] if len(l) else ["", 0.0]
                for l, p in zip(labels, probabilities)]


def glotlid_path():
    """Where ``hf download`` puts GlotLID."""
    home = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    name, revision, file = GLOTLID
    return os.path.join(home, "models--" + name.replace("/", "--"), "snapshots", revision, file)


# ---- the server ----

class Batcher:
    """One thread that scores whatever is waiting, so that the model is never used by two requests at once."""

    def __init__(self, score):
        self.score, self.waiting, self.known = score, queue.Queue(), {}
        self.items = self.scored = self.batches = 0
        self.seconds = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def __call__(self, items):
        future = Future()
        self.waiting.put((items, future))
        return future.result()

    def _run(self):
        while True:
            requests = [self.waiting.get()]
            while sum(len(items) for items, _ in requests) < BATCH_SIZE and not self.waiting.empty():
                requests.append(self.waiting.get())
            try:
                if len(self.known) > MEMORY:
                    self.known.clear()
                keys = [[json.dumps(item) for item in items] for items, _ in requests]
                new = {key: item for of_request, (items, _) in zip(keys, requests)
                       for key, item in zip(of_request, items) if key not in self.known}
                if new:
                    start = time.time()
                    self.known.update(zip(new, self.score(list(new.values())), strict=True))
                    self.seconds += time.time() - start
                    self.batches += 1
                self.items += sum(map(len, keys))
                self.scored += len(new)
                for of_request, (_, future) in zip(keys, requests):
                    future.set_result([self.known[key] for key in of_request])
            except Exception as e:  # noqa: BLE001 (every waiting request gets the error)
                for _, future in requests:
                    if not future.done():
                        future.set_exception(e)

    def summary(self):
        return (f"{self.items} items asked, {self.scored} scored in {self.batches} batches and {self.seconds:.1f} s; "
                "the others were repeats")


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 1024


def serve(score, path):
    """Answer requests at ``path`` in a background thread. Returns the server and its Batcher."""
    batcher = Batcher(score)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            line = self.rfile.readline()
            if not line:
                return
            try:
                answer = {"results": batcher(json.loads(line))}
            except Exception as e:  # noqa: BLE001 (the caller raises it)
                answer = {"error": f"{type(e).__name__}: {e}"}
            self.wfile.write(json.dumps(answer).encode() + b"\n")

    server = _Server(path, Handler)
    os.chmod(path, 0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, batcher


def main(kind, path, model):
    start = time.time()
    score = {"comet": Comet, "language": Language}[kind](model)
    score([score.test_item])
    _, batcher = serve(score, path)
    print(f"{kind} server ready after {time.time() - start:.0f} s: {model}", flush=True)
    # The process that started us holds the other end of our stdin. It closes when that process ends, however it ends.
    last = time.time()

    def report():
        nonlocal last
        while True:
            time.sleep(60)
            if batcher.items:
                print(f"{time.time() - last:.0f} s later: {batcher.summary()}", flush=True)
                last = time.time()
    threading.Thread(target=report, daemon=True).start()
    sys.stdin.read()
    print(f"stopping: {batcher.summary()}", flush=True)
    os._exit(0)


# ---- the other side ----

def ask(name, items):
    """The server's results for ``items``. Raises if it reports an error, is gone or doesn't answer in time."""
    folder = os.environ.get(SOCKETS)
    if not folder:
        raise RuntimeError(f"the {name} server isn't running ({SOCKETS} is not set)")
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(TIMEOUT)
        s.connect(os.path.join(folder, f"{name}.sock"))
        s.sendall(json.dumps(items).encode() + b"\n")
        with s.makefile("rb") as f:
            line = f.readline()
    if not line:
        raise RuntimeError(f"the {name} server closed the connection")
    answer = json.loads(line)
    if "error" in answer:
        raise RuntimeError(f"the {name} server failed: {answer['error']}")
    return answer["results"]


def python_of(name):
    """The Python of the server's environment."""
    return os.path.join(ROOT, ENVS[name], "bin", "python")


def needed_servers(cfg):
    """The scoring servers that the reward uses: name -> model."""
    models = {}
    if "cometkiwi" in cfg.reward.terms:
        models["comet"] = cfg.reward.comet_model
    if cfg.reward.target_language is not None:
        models["language"] = glotlid_path()
    return models


@contextlib.contextmanager
def servers(models, log_dir, commands=None, ready_seconds=600):
    """Run a server for each entry of ``models`` (name -> model) while the block runs. ``commands``: name -> command, for
    tests. Logs go to ``<log_dir>/server_<name>.log``."""
    if not models:
        yield
        return
    folder = tempfile.mkdtemp(prefix="score")      # in $TMPDIR; readable by us only
    # Not verl's libraries and paths: each environment brings its own.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH", "PYTHONHOME")}
    env.update(PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
    running = {}
    try:
        for name, model in models.items():
            command = (commands or {}).get(name) or [python_of(name), os.path.abspath(__file__), name]
            with open(os.path.join(log_dir, f"server_{name}.log"), "a") as log:
                running[name] = subprocess.Popen([*command, os.path.join(folder, f"{name}.sock"), model], env=env,
                                                 stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        end = time.time() + ready_seconds
        for name, process in running.items():
            while not os.path.exists(os.path.join(folder, f"{name}.sock")):
                if process.poll() is not None or time.time() > end:
                    what = "took too long to start" if process.poll() is None else "ended while starting"
                    raise RuntimeError(f"the {name} server {what}; see {log_dir}/server_{name}.log")
                time.sleep(0.2)
        os.environ[SOCKETS] = folder
        yield
    finally:
        os.environ.pop(SOCKETS, None)
        for process in running.values():
            process.stdin.close()
        for process in running.values():
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ENVS:
        sys.exit(__doc__)
    main(*sys.argv[1:])
