"""Helpers shared by the core's tests: made-up step directories, a made-up pipeline, a test runner.

Tests never read dataset content: every sentence, file and score in them is made up.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from typing import Any, Callable, Dict, Iterator, List, Mapping, Sequence

FAKE_STEP_SOURCE = '''"""A made-up step type for the core's tests."""
STEP_SETTINGS = {"model": REQUIRED, "batch_size": 8, "precision": "half"}
FILTER_SETTINGS = {"strict": False}
FINGERPRINT_SETTINGS = ["model", "precision"]
'''

PLAIN_STEP_SOURCE = '''"""A made-up step type without settings of its own."""
'''


def make_steps_dir() -> str:
    """A temporary steps folder with two made-up step types: ``scored`` (own environment) and ``plain``."""
    steps_dir = tempfile.mkdtemp(prefix="steps_")
    for step_type, source in (("scored", FAKE_STEP_SOURCE), ("plain", PLAIN_STEP_SOURCE)):
        os.makedirs(os.path.join(steps_dir, step_type))
        with open(os.path.join(steps_dir, step_type, "step.py"), "w", encoding="utf-8") as handle:
            handle.write(source)
    with open(os.path.join(steps_dir, "scored", "environment.yaml"), "w", encoding="utf-8") as handle:
        handle.write("dependencies: []\n")
    return steps_dir


def pipeline_dict(work_dir: str = "/made/up/work", raw_dir: str = "/made/up/raw") -> Dict[str, Any]:
    """A small valid pipeline yaml, as the dictionary ``yaml.safe_load`` would return."""
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 2}
    gpu = {"partition": "gpu", "gres": "gpu:a100:1", "time": "2:00:00", "mem_gb": 16, "cpus": 4}
    return {
        "name": "made_up",
        "raw_dir": raw_dir,
        "work_dir": work_dir,
        "source_language": "jpn",
        "target_language": "zho",
        "shard_size": 100,
        "sample": {"fraction": 0.5, "minimum_rows_per_corpus": 2, "seed": 1, "shard_size": 3},
        "report": {"length_bands": [10, 20, 40]},
        "single_job_slurm": dict(cpu),
        "files": [
            {"file_id": 1, "corpus": "first_corpus", "source": "first.jpn", "target": "first.zho"},
            {"file_id": 2, "corpus": "second_corpus-v1.1", "source": "second.jpn", "target": "second.zho_CN"},
        ],
        "ignore": ["notes.meta.jsonl.gz"],
        "steps": [
            {
                "name": "lengths",
                "type": "plain",
                "input": "all",
                "slurm": dict(cpu),
                "filters": {
                    "basic": {"input": "all", "keep": [{"column": "characters", "at_least": 1}]},
                },
            },
            {
                "name": "quality",
                "type": "scored",
                "model": "made-up/checkpoint",
                "input": ["lengths/basic"],
                "slurm": dict(gpu),
                "array_tasks": 4,
                "filters": {
                    "upper_half": {
                        "input": ["lengths/basic", "all"],
                        "keep": [{"column": "score", "drop_bottom_fraction": 0.5}],
                        "missing": "drop",
                        "strict": True,
                    },
                },
            },
        ],
    }


def expect_error(error_type: type, function: Callable[[], Any], *fragments: str) -> str:
    """Call ``function``; it must raise ``error_type`` with every fragment in its message."""
    try:
        function()
    except error_type as error:
        message = str(error)
        for fragment in fragments:
            assert fragment in message, f"'{fragment}' is not in the error message: {message}"
        return message
    raise AssertionError(f"{error_type.__name__} was not raised")


def run_tests(namespace: Mapping[str, Any]) -> None:
    """Run every ``test_*`` function of a test module, as ``python <test file>`` does."""
    functions = [value for name, value in sorted(namespace.items()) if name.startswith("test_") and callable(value)]
    for function in functions:
        function()
        print(f"ok  {function.__name__}")
    print(f"\n{len(functions)} passed")


# ----------------------------------------------------------------------------------------------
# A made-up, ingested pipeline with known column values (for the filter and report tests)
# ----------------------------------------------------------------------------------------------

# Ten made-up rows in two corpora, in ingest order: (file_id, line). Three shards of up to four rows.
MADE_UP_ROWS = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 1), (2, 2), (2, 3), (2, 4)]
MADE_UP_CORPORA = {1: "alpha", 2: "beta"}
# Known values per row, in the same order. The scores are 1 to 10, so quantiles can be worked out by hand.
MADE_UP_VALUES = {
    "score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    "source_characters": [5, 3, 8, 8, 2, 9, 4, 8, 1, 7],
    "longer_side": ["source", "target", "source", "equal", "target", "source", "equal", "source", "target", "source"],
    "source_is_empty": [False, False, False, False, True, False, False, False, True, False],
}


def made_up_source(file_id: int, line: int) -> str:
    """A made-up source sentence; it carries markup characters so that escaping in reports can be checked."""
    return f"作り物の文 <b>{MADE_UP_CORPORA[file_id]}</b> {line} です"


def made_up_target(file_id: int, line: int) -> str:
    return f"编造的句子 & {MADE_UP_CORPORA[file_id]} {line}"


def write_made_up_raw_files(lines_per_corpus: Mapping[int, int]) -> str:
    """A temporary raw folder with one made-up file pair per corpus of ``MADE_UP_CORPORA``; returns the folder."""
    raw_dir = tempfile.mkdtemp(prefix="raw_")
    for file_id, lines in lines_per_corpus.items():
        corpus = MADE_UP_CORPORA[file_id]
        for extension, make in (("jpn", made_up_source), ("zho", made_up_target)):
            with open(os.path.join(raw_dir, f"{corpus}.{extension}"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(make(file_id, line) + "\n" for line in range(1, lines + 1)))
    return raw_dir


def write_pipeline_yaml(raw: Mapping[str, Any], folder: Any = None) -> str:
    """Write a pipeline dictionary as a yaml file in a temporary folder; returns the file's path."""
    import yaml

    folder = folder or tempfile.mkdtemp(prefix="pipeline_")
    path = os.path.join(folder, f"pipeline_{len(os.listdir(folder))}.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(raw), handle, sort_keys=False, allow_unicode=True)
    return path


def reload_with(pipeline, change: Callable[[Dict[str, Any]], None], **load_options):
    """The pipeline again, from a copy of its yaml file to which ``change`` was applied (same work folder)."""
    import yaml

    from dataset_preprocessing.core import config

    with open(pipeline.path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    change(raw)
    load_options.setdefault("sample", False)
    return config.load_pipeline(write_pipeline_yaml(raw, os.path.dirname(pipeline.path)), **load_options)


def step_entry(raw: Dict[str, Any], name: str) -> Dict[str, Any]:
    """The entry of the step called ``name`` in a pipeline dictionary."""
    return next(step for step in raw["steps"] if step["name"] == name)


def real_step_entry(name: str) -> Dict[str, Any]:
    """The entry of a step in the real pipeline yaml, so that a step's test runs what is committed.

    Its input and the input of its filters are set to ``all``: in the real pipeline they name other
    steps' filters, and the test runs the step alone.
    """
    import yaml

    from dataset_preprocessing.core.config import PACKAGE_DIR

    with open(os.path.join(PACKAGE_DIR, "conf", "wmt25_jpn-zho.yaml"), encoding="utf-8") as handle:
        entry = step_entry(yaml.safe_load(handle), name)
    entry["input"] = "all"
    for one_filter in entry.get("filters", {}).values():
        one_filter["input"] = "all"
    return entry


@contextlib.contextmanager
def made_up_modules(**modules: Any) -> Iterator[None]:
    """While it is open, ``import <name>`` gives the made-up module given for that name.

    A step imports its model library inside ``compute``; a test puts a stand-in there, so the step
    runs without the library and without a model.
    """
    before = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in before.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def real_module_available(name: str) -> bool:
    """Whether a model library is installed in this environment (the controls with a real model need it)."""
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class MadeUpTokenizer:
    """Stands in for a Hugging Face tokenizer: every character of a text is one token.

    Around a single text it puts 2 special tokens, around and between two texts 4, as XLM-R does.
    It records the size of every call, so a test can see the batches.
    """

    def __init__(self) -> None:
        self.calls: List[int] = []

    def __call__(self, texts: Sequence[str], add_special_tokens: bool = True, truncation: bool = False, verbose: bool = True) -> Dict[str, Any]:
        assert isinstance(texts, list) and truncation is False, "the steps count tokens of lists of texts, without a cut"
        self.calls.append(len(texts))
        extra = 2 if add_special_tokens else 0
        return {"input_ids": [list(range(len(text) + extra)) for text in texts]}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 4 if pair else 2


def load_step_module(step_type: str):
    """The ``step.py`` of a step type as a module, for testing the functions in it."""
    import importlib.util

    from dataset_preprocessing.core.config import step_folder

    specification = importlib.util.spec_from_file_location(f"{step_type}_for_tests", os.path.join(step_folder(step_type), "step.py"))
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module  # a dataclass in the step file looks its module up there
    specification.loader.exec_module(module)
    return module


def made_up_pipeline_from_corpora(corpora: Mapping[str, Any], steps: Any, shard_size: int = 4, heldout_dir: Any = None):
    """Ingest made-up sentence pairs in several corpora into a new pipeline with the given step entries.

    ``corpora`` gives, per corpus name, a list of ``(source, target)``; the corpora get the file ids
    1, 2, ... in the order given, and row ``n`` of a list is line ``n + 1`` of its raw files.
    Returns the pipeline config, loaded from a yaml file as a launch would load it.
    """
    from dataset_preprocessing.core import config, ingest

    raw_dir = tempfile.mkdtemp(prefix="raw_")
    for corpus, pairs in corpora.items():
        for extension, side in (("jpn", 0), ("zho", 1)):
            with open(os.path.join(raw_dir, f"{corpus}.{extension}"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(pair[side] + "\n" for pair in pairs))
    raw = {
        "name": "made_up",
        "raw_dir": raw_dir,
        "work_dir": tempfile.mkdtemp(prefix="work_"),
        "source_language": "jpn",
        "target_language": "zho",
        "shard_size": shard_size,
        "report": {"length_bands": [10, 20]},
        "single_job_slurm": {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1},
        "files": [
            {"file_id": file_id, "corpus": corpus, "source": f"{corpus}.jpn", "target": f"{corpus}.zho"}
            for file_id, corpus in enumerate(corpora, start=1)
        ],
        "steps": list(steps),
    }
    if heldout_dir is not None:
        raw["heldout_dir"] = heldout_dir
    pipeline = config.load_pipeline(write_pipeline_yaml(raw), sample=False)
    ingest.ingest(pipeline)
    return pipeline


def made_up_pipeline_from_pairs(pairs: Any, steps: Any, shard_size: int = 4, heldout_dir: Any = None):
    """Ingest made-up sentence pairs as one corpus (``made_up``, file id 1); see ``made_up_pipeline_from_corpora``."""
    return made_up_pipeline_from_corpora({"made_up": pairs}, steps, shard_size, heldout_dir)


def compute_step(pipeline, step_name: str, rows: Any = None) -> None:
    """Run pass 1 of a step in this process, as one task, for the rows that have no value yet.

    Without the worker's wait for a GPU: once a test has loaded a real model, this process holds the
    GPU, and on the cluster (one process per GPU) the wait's probe, a process of its own, is refused.
    """
    from dataset_preprocessing.core import runner, worker

    plan = runner.plan_compute(pipeline, step_name, rows=rows, tasks=1)
    if plan.pending:
        record = runner.plan_record(plan, pipeline, "in-process")
        record["slurm"]["gres"] = None  # the worker waits only for a launch that asked Slurm for a GPU
        summary = worker.run_task(record, 0, pipeline=pipeline)
        assert summary.shards_failed == 0, f"{summary.shards_failed} shard(s) of '{step_name}' failed"


def expected_fake_values(row: Any, model: str = "made-up-model"):
    """What the ``fake_score`` step must compute for a made-up row, worked out from the row id alone.

    Returns ``(score as float32, characters in the source)``. A test compares stored values with
    these, which shows that every value sits with the row whose text it was computed from.
    """
    import numpy as np

    module = load_step_module("fake_score")
    source, target = made_up_source(*row), made_up_target(*row)
    return np.float32(module.fake_score(source, target, model)), len(source)


def made_up_scored_pipeline(
    filters: Any = None,
    rows_with_quality: Any = None,
    values: Any = None,
    quality_step: Any = None,
):
    """Ingest the ten made-up rows and store known values for two steps of type ``fake_score``.

    ``lengths`` has every row. ``quality`` has every row, or only ``rows_with_quality`` (a list of
    ``(file_id, line)``). ``filters`` are the filters of ``quality``; ``quality_step`` replaces other
    keys of its entry (``slurm``, ``array_tasks``). ``values`` replaces columns of ``MADE_UP_VALUES``.
    Returns the pipeline config, loaded from a yaml file as a launch would load it.
    """
    import numpy as np

    from dataset_preprocessing.core import config, ingest, rows, store

    raw_dir = write_made_up_raw_files(
        {file_id: sum(1 for one_file_id, _ in MADE_UP_ROWS if one_file_id == file_id) for file_id in MADE_UP_CORPORA}
    )
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    raw = {
        "name": "made_up",
        "raw_dir": raw_dir,
        "work_dir": tempfile.mkdtemp(prefix="work_"),
        "source_language": "jpn",
        "target_language": "zho",
        "shard_size": 4,
        "report": {"length_bands": [10]},
        "single_job_slurm": dict(cpu),
        "files": [
            {"file_id": file_id, "corpus": corpus, "source": f"{corpus}.jpn", "target": f"{corpus}.zho"}
            for file_id, corpus in MADE_UP_CORPORA.items()
        ],
        "steps": [
            {"name": "lengths", "type": "fake_score", "input": "all", "slurm": dict(cpu),
             "filters": {"short": {"input": "all", "keep": [{"column": "source_characters", "at_most": 5}]}}},
            {"name": "quality", "type": "fake_score", "input": "all", "slurm": dict(cpu), "filters": filters or {}},
        ],
    }
    step_entry(raw, "quality").update(quality_step or {})
    pipeline = config.load_pipeline(write_pipeline_yaml(raw), sample=False)
    ingest.ingest(pipeline)

    known = dict(MADE_UP_VALUES)
    known.update(values or {})
    dtypes = {"score": np.float32, "source_characters": np.int32, "longer_side": object, "source_is_empty": bool}
    work_folder = store.WorkFolder(pipeline.work_folder)
    position_of = {row: position for position, row in enumerate(MADE_UP_ROWS)}
    for step in pipeline.steps:
        wanted = MADE_UP_ROWS if step.name == "lengths" or rows_with_quality is None else rows_with_quality
        for shard in work_folder.shard_indices():
            file_id, line = rows.split_row_keys(work_folder.read_shard_rows(shard))
            shard_rows = [row for row in zip(file_id.tolist(), line.tolist()) if row in wanted]
            if not shard_rows:
                continue
            columns = {
                name: np.array([known[name][position_of[row]] for row in shard_rows], dtype=dtypes[name]) for name in known
            }
            keys = rows.row_keys([row[0] for row in shard_rows], [row[1] for row in shard_rows])
            store.write_columns(work_folder, step.name, shard, keys, columns, step.fingerprint, seconds=0.0)
    return pipeline
