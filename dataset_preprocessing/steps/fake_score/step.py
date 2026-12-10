"""A made-up step for testing the pipeline itself (features/17_dataset_preprocessing, todo D1).

It needs no model: the score of a pair is a number between 0 and 1 derived from a hash of its text,
so the same pair always gets the same score. It also records every ``compute`` call in
``steps/<step name>/compute_calls.tsv`` in the work folder, so a test can check that a row is
computed once and that a resumed run only computes what was missing.

Two environment variables let a test break a run on purpose:

    FAKE_SCORE_FAIL_SHARDS=1,3    compute raises an error for these shards
    FAKE_SCORE_KILL_ON_CALL=3     the process kills itself (SIGKILL) at the start of its third compute
                                  call, as a time limit or a scancel would in the middle of a shard
"""

from __future__ import annotations

import hashlib
import os
import signal
from typing import Dict, List, Sequence, Tuple

from dataset_preprocessing.core.step import Column, ShardRows, Step
from dataset_preprocessing.core.store import WorkFolder

STEP_SETTINGS = {"model": "made-up-model", "precision": "half", "batch_size": 8}
FILTER_SETTINGS = {}
FINGERPRINT_SETTINGS = ["model", "precision"]

CALLS_FILE_NAME = "compute_calls.tsv"


def fake_score(source: str, target: str, model: str) -> float:
    """A number in [0, 1) that depends only on the pair's text and the made-up model name."""
    digest = hashlib.blake2b(f"{model}\n{source}\n{target}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") / 2**32


class FakeScoreStep(Step):
    """Scores made-up rows deterministically and counts its calls."""

    columns = {
        "score": Column("float32", "a made-up score between 0 and 1"),
        "source_characters": Column("int32", "characters in the source"),
        "longer_side": Column("str", "which side has more characters: source, target or equal"),
        "source_is_empty": Column("bool", "the source has no characters"),
    }

    calls_in_this_process = 0

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        self._break_on_purpose(rows)
        model = str(self.settings["model"])
        longer_side = []
        for source, target in zip(rows.source, rows.target):
            longer_side.append("equal" if len(source) == len(target) else "source" if len(source) > len(target) else "target")
        self._record_call(rows)
        return {
            "score": [fake_score(source, target, model) for source, target in zip(rows.source, rows.target)],
            "source_characters": [len(source) for source in rows.source],
            "longer_side": longer_side,
            "source_is_empty": [not source for source in rows.source],
        }

    def _break_on_purpose(self, rows: ShardRows) -> None:
        """The test hooks of the module docstring."""
        FakeScoreStep.calls_in_this_process += 1
        if os.environ.get("FAKE_SCORE_KILL_ON_CALL") == str(FakeScoreStep.calls_in_this_process):
            os.kill(os.getpid(), signal.SIGKILL)
        if str(rows.shard) in os.environ.get("FAKE_SCORE_FAIL_SHARDS", "").split(","):
            raise RuntimeError(f"a made-up failure of shard {rows.shard}")

    def calls_file(self) -> str:
        return os.path.join(WorkFolder(self.pipeline.work_folder).step_dir(self.name), CALLS_FILE_NAME)

    def _record_call(self, rows: ShardRows) -> None:
        """Append ``<shard> <rows>`` to the calls file: one line per compute call."""
        path = self.calls_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{rows.shard}\t{len(rows)}\n")

    def compute_calls(self) -> List[Tuple[int, int]]:
        """Every compute call so far, as ``(shard, rows)``."""
        if not os.path.isfile(self.calls_file()):
            return []
        with open(self.calls_file(), encoding="utf-8") as handle:
            return [tuple(int(field) for field in line.split("\t")) for line in handle if line.strip()]
