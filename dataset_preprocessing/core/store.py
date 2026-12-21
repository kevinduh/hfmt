"""The work folder: where shards, columns, markers and row lists live.

Everything a pipeline writes goes under ``$HFMT_PREPROCESS_WORK_DIR/<pipeline name>/``:

    pipeline.yaml  git_rev                          resolved config as launched
    shards/files.tsv                                file_id, corpus name, source file, target file, lines
    shards/manifest.json                            per file: size, mtime, line count; shard layout
    shards/shard-00000.<source>  .<target>          text, copied once at ingest
    shards/shard-00000.parquet                      file_id, line of each row of the shard
    steps/<step>/columns/shard-00000.parquet        pass 1: that step's columns for the shard
    steps/<step>/columns/shard-00000.done.json      rows with a value, seconds, host, job id, fingerprint
    steps/<step>/columns/shard-00000.failed.json    the error of the last attempt, if it failed
    steps/<step>/logs/                              per launch: the plan (compute-<launch>.json) and the logs
    steps/<step>/filters/<filter>/kept.parquet      pass 2: the row list (file_id, line)
    steps/<step>/filters/<filter>/filter.yaml       input, parameters, resolved thresholds, counts
    report/statistics.json  sections.json  figures/   the numbers of every column, and what the steps add to their pages
    exports/<step>.<filter>/                        training files of a row list: its rows as text, export.yaml

**Columns are computed once.** A step's file for a shard holds the rows that have a value, with
their ``file_id`` and ``line``, in the shard's row order. It may hold only some of the shard's rows:
a later run on more rows merges the new rows in. The ``.done.json`` marker beside it says what
produced the values (the step's fingerprint). A file without a marker, or whose marker has another
fingerprint, holds no values as far as the pipeline is concerned.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import os
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write_json, atomic_write_parquet, atomic_write_text
from dataset_preprocessing.core.config import (
    GIT_REVISION_NAME,
    PIPELINE_YAML_NAME,
    PipelineConfig,
    PipelineError,
    load_pipeline,
)

ROW_ID_COLUMNS = ("file_id", "line")
READ_WORKERS = min(8, os.cpu_count() or 1)  # threads that read the shards of a table side by side
FILES_TABLE_FIELDS = ("file_id", "corpus", "source", "target", "lines")
_SHARD_ROWS_PATTERN = re.compile(r"^shard-(\d{5,})\.parquet$")

DONE = "done"  # the shard's file holds values made by the current fingerprint
STALE = "stale"  # it holds values made by another fingerprint (another checkpoint or precision)
MISSING = "missing"  # there is no finished file for the shard

EXPORT_RECORD_NAME = "export.yaml"  # in an export's folder, written last: what the two text files hold


class StoreError(PipelineError):
    """A file in the work folder that is absent, misaligned or made by something else."""


@dataclass(frozen=True)
class CorpusFileRecord:
    """One line of ``shards/files.tsv``: a raw file pair as it was ingested."""

    file_id: int
    corpus: str
    source: str
    target: str
    lines: int


@dataclass
class ShardColumns:
    """A step's values for one shard: the rows that have a value, in shard order, and their columns."""

    keys: np.ndarray
    columns: Dict[str, np.ndarray]


@dataclass
class Table:
    """Columns of several steps side by side for a set of rows, in ingest order (see ``load_table``).

    A row may have no value in a column (the step was not run on it): ``present[name]`` says which
    rows do, and the column holds a filler there (NaN, 0, False or None).
    """

    keys: np.ndarray
    file_id: np.ndarray
    line: np.ndarray
    corpus: np.ndarray
    columns: Dict[str, np.ndarray]
    present: Dict[str, np.ndarray]

    def __len__(self) -> int:
        return int(self.keys.size)

    def coverage(self, name: str) -> int:
        """How many of the table's rows have a value in the column."""
        return int(self.present[name].sum())


def shard_name(shard: int) -> str:
    """``shard-00000`` for shard 0."""
    return f"shard-{shard:05d}"


def read_lines(path: str) -> List[str]:
    """The lines of a text file, without the line breaks.

    Lines are split on the line feed only, as ingest wrote them. ``str.splitlines`` would also
    split at a carriage return or a Unicode line separator inside a sentence and shift every later row.
    """
    with open(path, encoding="utf-8", newline="\n") as handle:
        lines = handle.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the split leaves one empty string after the last line feed
    return lines


class WorkFolder:
    """The paths inside one pipeline's work folder, and the reads and writes of its shard files."""

    def __init__(self, root: str) -> None:
        self.root = root

    # -- paths ---------------------------------------------------------------------------------

    @property
    def pipeline_yaml(self) -> str:
        return os.path.join(self.root, PIPELINE_YAML_NAME)

    @property
    def git_rev(self) -> str:
        return os.path.join(self.root, GIT_REVISION_NAME)

    @property
    def shards_dir(self) -> str:
        return os.path.join(self.root, "shards")

    @property
    def files_table(self) -> str:
        return os.path.join(self.shards_dir, "files.tsv")

    @property
    def manifest(self) -> str:
        return os.path.join(self.shards_dir, "manifest.json")

    def shard_text(self, shard: int, language: str) -> str:
        """One side of a shard's text, e.g. ``shards/shard-00000.jpn``."""
        return os.path.join(self.shards_dir, f"{shard_name(shard)}.{language}")

    def shard_rows(self, shard: int) -> str:
        """The row ids of a shard, in the order of its text lines."""
        return os.path.join(self.shards_dir, f"{shard_name(shard)}.parquet")

    def step_dir(self, step: str) -> str:
        return os.path.join(self.root, "steps", step)

    def columns(self, step: str, shard: int) -> str:
        return os.path.join(self.step_dir(step), "columns", f"{shard_name(shard)}.parquet")

    def marker(self, step: str, shard: int) -> str:
        return os.path.join(self.step_dir(step), "columns", f"{shard_name(shard)}.done.json")

    def failure(self, step: str, shard: int) -> str:
        """The marker of a (step, shard) whose last attempt failed; removed when the shard is written."""
        return os.path.join(self.step_dir(step), "columns", f"{shard_name(shard)}.failed.json")

    def logs_dir(self, step: str) -> str:
        return os.path.join(self.step_dir(step), "logs")

    @property
    def pipeline_logs_dir(self) -> str:
        """Logs of jobs that belong to no step (the ingest)."""
        return os.path.join(self.root, "logs")

    @property
    def report_dir(self) -> str:
        """The report page of the pipeline and its numbers."""
        return os.path.join(self.root, "report")

    def filter_dir(self, step: str, filter_name: str) -> str:
        return os.path.join(self.step_dir(step), "filters", filter_name)

    def filter_row_list(self, step: str, filter_name: str) -> str:
        return os.path.join(self.filter_dir(step, filter_name), "kept.parquet")

    def filter_yaml(self, step: str, filter_name: str) -> str:
        return os.path.join(self.filter_dir(step, filter_name), "filter.yaml")

    @property
    def exports_dir(self) -> str:
        return os.path.join(self.root, "exports")

    def export_dir(self, row_list: str) -> str:
        """The folder of a row list's export: ``exports/<step>.<filter name>`` (``exports/all`` for every row)."""
        return os.path.join(self.exports_dir, row_list.replace("/", "."))

    def export_text(self, row_list: str, language: str) -> str:
        """One side of an export, e.g. ``exports/language_id.jpn_cmn/language_id.jpn_cmn.jpn``."""
        folder = self.export_dir(row_list)
        return os.path.join(folder, f"{os.path.basename(folder)}.{language}")

    def export_record(self, row_list: str) -> str:
        return os.path.join(self.export_dir(row_list), EXPORT_RECORD_NAME)

    # -- shards --------------------------------------------------------------------------------

    def shard_indices(self) -> List[int]:
        """The shards that were ingested, in order."""
        if not os.path.isdir(self.shards_dir):
            raise StoreError(f"Nothing has been ingested into {self.root} (no shards folder).")
        matches = (_SHARD_ROWS_PATTERN.match(name) for name in os.listdir(self.shards_dir))
        return sorted(int(match.group(1)) for match in matches if match)

    def write_shard_rows(self, shard: int, keys: np.ndarray) -> None:
        """Write the row ids of a shard, in the order of its text lines."""
        atomic_write_parquet(self.shard_rows(shard), rows_module.row_table(keys))

    def read_shard_rows(self, shard: int) -> np.ndarray:
        """The row keys of a shard, in the order of its text lines."""
        path = self.shard_rows(shard)
        if not os.path.isfile(path):
            raise StoreError(f"Shard {shard} was not ingested (no {path}).")
        return rows_module.keys_of_table(pq.read_table(path, columns=list(ROW_ID_COLUMNS)))

    def read_shard_text(self, shard: int, language: str) -> List[str]:
        """One side of a shard as a list of lines, one per row, without the line breaks."""
        path = self.shard_text(shard, language)
        if not os.path.isfile(path):
            raise StoreError(f"Shard {shard} has no text for '{language}' (no {path}).")
        return read_lines(path)

    def all_row_keys(self) -> np.ndarray:
        """Every ingested row: the row list ``all`` (sorted row keys)."""
        shards = self.shard_indices()
        if not shards:
            raise StoreError(f"Nothing has been ingested into {self.root} (no shards).")
        return rows_module.sorted_unique(np.concatenate([self.read_shard_rows(shard) for shard in shards]))

    # -- the table of raw files ----------------------------------------------------------------

    def write_files_table(self, records: Sequence[CorpusFileRecord]) -> None:
        """Write ``shards/files.tsv``: which raw file each ``file_id`` is, and how many lines it has."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
        writer.writerow(FILES_TABLE_FIELDS)
        for record in records:
            writer.writerow([getattr(record, name) for name in FILES_TABLE_FIELDS])
        atomic_write_text(self.files_table, buffer.getvalue())

    def read_files_table(self) -> List[CorpusFileRecord]:
        """Read ``shards/files.tsv``."""
        if not os.path.isfile(self.files_table):
            raise StoreError(f"Nothing has been ingested into {self.root} (no {self.files_table}).")
        with open(self.files_table, encoding="utf-8", newline="") as handle:
            return [
                CorpusFileRecord(
                    file_id=int(row["file_id"]),
                    corpus=row["corpus"],
                    source=row["source"],
                    target=row["target"],
                    lines=int(row["lines"]),
                )
                for row in csv.DictReader(handle, delimiter="\t")
            ]


# ----------------------------------------------------------------------------------------------
# A step's columns for one shard
# ----------------------------------------------------------------------------------------------


def _read_json(path: str) -> Optional[dict]:
    """The content of a JSON file, or None when there is no such file."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def read_marker(work_folder: WorkFolder, step: str, shard: int) -> Optional[dict]:
    """The ``.done.json`` marker of a (step, shard), or None when there is none."""
    return _read_json(work_folder.marker(step, shard))


def shard_state(work_folder: WorkFolder, step: str, shard: int, fingerprint: str) -> str:
    """``DONE``, ``STALE`` or ``MISSING`` for a (step, shard) under the step's current fingerprint.

    DONE says the file is valid, not that every row has a value: see ``rows_with_value``.
    """
    marker = read_marker(work_folder, step, shard)
    if marker is None or not os.path.isfile(work_folder.columns(step, shard)):
        return MISSING
    return DONE if marker.get("fingerprint") == fingerprint else STALE


def write_failure(work_folder: WorkFolder, step: str, shard: int, error: BaseException) -> dict:
    """Record that the last attempt at a (step, shard) failed. The traceback is in the task's log."""
    failure = {
        "error": type(error).__name__,
        "message": str(error)[:500],
        "host": socket.gethostname(),
        "job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "failed_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(work_folder.failure(step, shard), failure)
    return failure


def read_failure(work_folder: WorkFolder, step: str, shard: int) -> Optional[dict]:
    """The failure marker of a (step, shard), or None when its last attempt did not fail."""
    return _read_json(work_folder.failure(step, shard))


def clear_failure(work_folder: WorkFolder, step: str, shard: int) -> None:
    """Remove the failure marker of a (step, shard), if there is one."""
    try:
        os.remove(work_folder.failure(step, shard))
    except FileNotFoundError:
        pass


def _positions_in_shard(shard_keys: np.ndarray, keys: np.ndarray, what: str) -> np.ndarray:
    """Where each of ``keys`` sits in the shard. Fails if one is not a row of the shard."""
    if keys.size == shard_keys.size and np.array_equal(keys, shard_keys):  # the usual case: every row of the shard
        return np.arange(keys.size, dtype=np.int64)
    order = np.argsort(shard_keys, kind="stable")
    sorted_shard_keys = shard_keys[order]
    found = np.searchsorted(sorted_shard_keys, keys)
    found = np.minimum(found, sorted_shard_keys.size - 1) if sorted_shard_keys.size else found
    if keys.size and (sorted_shard_keys.size == 0 or not np.array_equal(sorted_shard_keys[found], keys)):
        raise StoreError(f"{what}: it holds rows that are not rows of the shard.")
    return order[found] if keys.size else np.zeros(0, dtype=np.int64)


def _to_numpy(column: pa.ChunkedArray) -> np.ndarray:
    """A Parquet column as a numpy array; strings become an object array."""
    return column.combine_chunks().to_numpy(zero_copy_only=False)


def _to_arrow(values: np.ndarray, name: str) -> pa.Array:
    values = np.asarray(values)
    if values.dtype == object or values.dtype.kind in "US":
        return pa.array(values.tolist(), type=pa.string())
    if values.dtype.kind not in "biuf":
        raise StoreError(f"Column '{name}': unsupported type {values.dtype} (numbers, booleans and strings only).")
    return pa.array(values)


def read_columns(
    work_folder: WorkFolder,
    step: str,
    shard: int,
    fingerprint: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
) -> Optional[ShardColumns]:
    """A step's values for a shard, or None when it has none.

    With ``fingerprint`` given, a file made by another fingerprint counts as holding nothing. The
    file is refused if its rows are not rows of the shard in the shard's order: its text lines
    would then belong to other rows.
    """
    marker = read_marker(work_folder, step, shard)
    path = work_folder.columns(step, shard)
    if marker is None or not os.path.isfile(path):
        return None
    if fingerprint is not None and marker.get("fingerprint") != fingerprint:
        return None
    wanted = None if columns is None else [*ROW_ID_COLUMNS, *columns]
    try:
        table = pq.read_table(path, columns=wanted)
    except (pa.ArrowInvalid, KeyError) as error:
        raise StoreError(f"{path}: cannot read the columns {columns}: {error}") from error
    keys = rows_module.keys_of_table(table)
    positions = _positions_in_shard(work_folder.read_shard_rows(shard), keys, path)
    if positions.size > 1 and not np.all(np.diff(positions) > 0):
        raise StoreError(f"{path}: its rows are not in the shard's order, or a row is repeated.")
    names = [name for name in table.column_names if name not in ROW_ID_COLUMNS]
    return ShardColumns(keys=keys, columns={name: _to_numpy(table.column(name)) for name in names})


def rows_with_value(work_folder: WorkFolder, step: str, shard: int, fingerprint: str) -> np.ndarray:
    """The row keys of a shard that have a value from this step under the current fingerprint."""
    existing = read_columns(work_folder, step, shard, fingerprint=fingerprint, columns=[])
    return existing.keys if existing is not None else np.zeros(0, dtype=np.int64)


def write_columns(
    work_folder: WorkFolder,
    step: str,
    shard: int,
    keys: np.ndarray,
    columns: Mapping[str, np.ndarray],
    fingerprint: str,
    seconds: float,
    replace: bool = False,
) -> dict:
    """Write a step's values for some rows of a shard, merged into what the shard's file already holds.

    Rows already in the file keep their values unless they are given again. The marker is written
    last, so a job killed at any point leaves the previous file and marker. Returns the marker.

    ``replace`` discards the existing file (used to recompute a stale shard). Without it, merging
    into a file made by another fingerprint is refused: the two halves would not be comparable.
    """
    keys = np.asarray(keys, dtype=np.int64)
    columns = {name: np.asarray(values) for name, values in columns.items()}
    path = work_folder.columns(step, shard)
    for name, values in columns.items():
        if name in ROW_ID_COLUMNS:
            raise StoreError(f"{path}: a step's column cannot be called '{name}'.")
        if values.shape != keys.shape:
            raise StoreError(f"{path}: column '{name}' has {values.size} values for {keys.size} rows.")
    if np.unique(keys).size != keys.size:
        raise StoreError(f"{path}: a row was given twice.")
    shard_keys = work_folder.read_shard_rows(shard)
    _positions_in_shard(shard_keys, keys, f"Values for {path}")

    state = shard_state(work_folder, step, shard, fingerprint)
    if state == STALE and not replace:
        raise StoreError(
            f"{path} was made by another checkpoint or precision (its fingerprint differs). "
            "Recompute the step's stale shards with --rerun-stale."
        )
    rows_computed = int(keys.size)
    existing = read_columns(work_folder, step, shard, fingerprint=fingerprint) if state == DONE and not replace else None
    if existing is not None:
        if set(existing.columns) != set(columns):
            raise StoreError(
                f"{path} holds the columns {sorted(existing.columns)}, but the new values have {sorted(columns)}."
            )
        kept = ~np.isin(existing.keys, keys)
        keys = np.concatenate([existing.keys[kept], keys])
        columns = {name: np.concatenate([existing.columns[name][kept], columns[name]]) for name in columns}

    in_shard_order = np.argsort(_positions_in_shard(shard_keys, keys, path), kind="stable")
    keys = keys[in_shard_order]
    table = rows_module.row_table(keys)
    for name, values in columns.items():
        table = table.append_column(name, _to_arrow(values[in_shard_order], name))
    atomic_write_parquet(path, table)

    marker = {
        "rows_with_value": int(keys.size),
        "rows_computed": rows_computed,
        "seconds": round(float(seconds), 3),
        "host": socket.gethostname(),
        "job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "fingerprint": fingerprint,
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(work_folder.marker(step, shard), marker)
    return marker


# ----------------------------------------------------------------------------------------------
# One table from several steps
# ----------------------------------------------------------------------------------------------


def _filler(values: np.ndarray, size: int) -> np.ndarray:
    """An array of ``size`` fillers of the same type as ``values`` (for rows without a value)."""
    if values.dtype.kind == "f":
        return np.full(size, np.nan, dtype=values.dtype)
    if values.dtype == object:
        return np.full(size, None, dtype=object)
    return np.zeros(size, dtype=values.dtype)


def load_table(
    pipeline: Union[PipelineConfig, WorkFolder, str],
    columns: Sequence[str],
    rows: Union[None, str, Sequence[str], np.ndarray] = None,
) -> Table:
    """One table with the named columns from any steps, for use in a filter, a report or a notebook.

    ``pipeline``: a pipeline yaml path, a loaded ``PipelineConfig``, or a ``WorkFolder``. With a config,
    values made by a checkpoint other than the configured one are left out (the shard is stale).
    ``columns``: names of the form ``<step>.<column>``.
    ``rows``: None for every ingested row, a row-list name or several (``all``, ``<step>/<filter>``;
    several means the rows in every one), or an array of row keys.

    The table is in ingest order and always carries ``file_id``, ``line`` and the corpus name.
    """
    if isinstance(pipeline, str):
        pipeline = load_pipeline(pipeline)
    if isinstance(pipeline, PipelineConfig):
        work_folder = WorkFolder(pipeline.work_folder)
        fingerprints = {step.name: step.fingerprint for step in pipeline.steps}
    else:
        work_folder, fingerprints = pipeline, {}

    by_step: Dict[str, List[str]] = {}
    for name in columns:
        step, separator, column = name.partition(".")
        if not separator or not step or not column:
            raise StoreError(f"Column '{name}': expected '<step>.<column>'.")
        by_step.setdefault(step, []).append(column)

    if rows is None:
        wanted = None
    elif isinstance(rows, np.ndarray):
        wanted = rows_module.sorted_unique(rows)
    else:
        wanted = rows_module.resolve_row_list(rows, work_folder)

    def read_shard(shard: int) -> Optional[Tuple[np.ndarray, Dict[str, Optional[np.ndarray]], Dict[str, np.ndarray]]]:
        """The wanted rows of one shard: their keys, and per column the values (None: the shard has none) and which rows have one."""
        shard_keys = work_folder.read_shard_rows(shard)
        selected = np.ones(shard_keys.size, dtype=bool) if wanted is None else rows_module.contains(wanted, shard_keys)
        if not selected.any():
            return None
        values_of: Dict[str, Optional[np.ndarray]] = {}
        present_of: Dict[str, np.ndarray] = {}
        for step, step_columns in by_step.items():
            found = read_columns(work_folder, step, shard, fingerprint=fingerprints.get(step), columns=step_columns)
            positions = None if found is None else _positions_in_shard(shard_keys, found.keys, work_folder.columns(step, shard))
            for column in step_columns:
                name = f"{step}.{column}"
                present = np.zeros(shard_keys.size, dtype=bool)
                if found is None:
                    values_of[name] = None  # the type is not known yet: filled in below
                else:
                    values = _filler(found.columns[column], shard_keys.size)
                    values[positions] = found.columns[column]
                    present[positions] = True
                    values_of[name] = values[selected]
                present_of[name] = present[selected]
        return shard_keys[selected], values_of, present_of

    # The shards are read in threads (reading Parquet releases the GIL) and joined in their order.
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        shard_parts = [part for part in pool.map(read_shard, work_folder.shard_indices()) if part is not None]
    key_parts: List[np.ndarray] = [part[0] for part in shard_parts]
    value_parts: Dict[str, List[Optional[np.ndarray]]] = {name: [part[1][name] for part in shard_parts] for name in columns}
    present_parts: Dict[str, List[np.ndarray]] = {name: [part[2][name] for part in shard_parts] for name in columns}

    keys = np.concatenate(key_parts) if key_parts else np.zeros(0, dtype=np.int64)
    file_id, line = rows_module.split_row_keys(keys)
    corpus_of_file = {record.file_id: record.corpus for record in work_folder.read_files_table()}
    unknown = sorted(set(np.unique(file_id).tolist()) - set(corpus_of_file))
    if unknown:
        raise StoreError(f"Rows of file id(s) {unknown} are in the shards but not in {work_folder.files_table}.")
    corpus = np.empty(keys.size, dtype=object)
    for one_file_id, name in corpus_of_file.items():
        corpus[file_id == one_file_id] = name

    table_columns: Dict[str, np.ndarray] = {}
    table_present: Dict[str, np.ndarray] = {}
    for name in columns:
        sizes = [part.size for part in key_parts]
        example = next((part for part in value_parts[name] if part is not None), None)
        if example is None:  # no shard has a value: the column is all fillers
            example = np.zeros(0, dtype=np.float64)
        parts = [_filler(example, size) if part is None else part for part, size in zip(value_parts[name], sizes)]
        table_columns[name] = np.concatenate(parts) if parts else _filler(example, 0)
        table_present[name] = np.concatenate(present_parts[name]) if parts else np.zeros(0, dtype=bool)
    return Table(keys=keys, file_id=file_id, line=line, corpus=corpus, columns=table_columns, present=table_present)
