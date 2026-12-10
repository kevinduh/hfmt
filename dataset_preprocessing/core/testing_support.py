"""Helpers shared by the core's tests: made-up step directories, a made-up pipeline, a test runner.

Tests never read dataset content: every sentence, file and score in them is made up.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Callable, Dict, Mapping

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
        "report": {"sample_rows": 5, "length_bands": [10, 20, 40]},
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
                        "input": ["lengths/basic", "subsets/pool"],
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
