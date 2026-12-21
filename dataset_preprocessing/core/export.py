"""Export: the rows of one row list as training files.

``launch.sh export <pipeline yaml> <row list>`` runs this module as one job:

    python -m dataset_preprocessing.core.export <pipeline yaml> <row list> [--sample]

For the row list ``<step>/<filter name>`` it writes, under ``<work folder>/exports/<step>.<filter name>/``:

    <step>.<filter name>.<source language>     the source of every row of the row list, one row per line
    <step>.<filter name>.<target language>     the target of the same rows, in the same order
    export.yaml                                the row list and its digest, the rows per corpus, the files' checksums

The text is copied unchanged from the shards, in the order of the ingest, so line n of the two
files is one row. The record is written last: a folder without ``export.yaml`` is an export that
did not finish. ``status`` says whether the row list is still the one an export was made from.

hfmt's training reads the files with ``datasets.load_dataset("text")``, which ends a line at a
carriage return as well as at a line feed (read in the source of ``datasets`` 4.8 to 5.2, not
run). A carriage return inside a row would shift every later row of that side, so the export
stops on one, with the row's id.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write, atomic_write_text
from dataset_preprocessing.core.config import (
    PipelineConfig,
    PipelineError,
    check_row_list_name,
    command_parser,
    git_revision,
    run_command,
    save_resolved,
)
from dataset_preprocessing.core.filtering import row_list_digest
from dataset_preprocessing.core.store import EXPORT_RECORD_NAME, WorkFolder

CARRIAGE_RETURN = "\r"


class ExportError(PipelineError):
    """An export that cannot be written as line-aligned files."""


@dataclass(frozen=True)
class ExportSummary:
    """What one export wrote. Counts and paths only."""

    row_list: str
    rows: int
    source_path: str
    target_path: str
    record_path: str


def rows_per_shard(work_folder: WorkFolder, wanted: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """Per shard that holds a wanted row: the shard and the positions of its wanted rows, in the shard's order.

    Fails when a wanted row is in no shard: the row list was then made from another ingest.
    """
    selection = []
    found = 0
    for shard in work_folder.shard_indices():
        positions = np.flatnonzero(rows_module.contains(wanted, work_folder.read_shard_rows(shard)))
        if positions.size:
            selection.append((shard, positions))
            found += int(positions.size)
    if found != wanted.size:
        raise ExportError(
            f"The row list holds {wanted.size:,} rows, but {found:,} of them are in the shards of {work_folder.root}. "
            "It was made from another ingest: run its filter again."
        )
    return selection


def write_side(work_folder: WorkFolder, language: str, selection: Sequence[Tuple[int, np.ndarray]], path: str) -> str:
    """Write one side of the selected rows to ``path``, one row per line. Returns the file's SHA-256."""
    checksum = hashlib.sha256()

    def write(temporary_path: str) -> None:
        with open(temporary_path, "w", encoding="utf-8", newline="\n") as handle:
            for shard, positions in selection:
                lines = work_folder.read_shard_text(shard, language)
                block = "".join(lines[position] + "\n" for position in positions)
                if CARRIAGE_RETURN in block:
                    position = next(position for position in positions if CARRIAGE_RETURN in lines[position])
                    file_id, line = rows_module.split_row_keys(work_folder.read_shard_rows(shard)[[position]])
                    raise ExportError(
                        f"The '{language}' text of the row (file_id {int(file_id[0])}, line {int(line[0])}) holds a carriage "
                        "return, which the training's reader takes as the end of a line. Leave the row out with a filter."
                    )
                handle.write(block)
                checksum.update(block.encode("utf-8"))

    atomic_write(path, write)
    return checksum.hexdigest()


def rows_per_corpus(work_folder: WorkFolder, keys: np.ndarray) -> List[Dict[str, object]]:
    """How many of the rows each corpus has, for the corpora that have any, in the order of their file ids."""
    corpus_of = {record.file_id: record.corpus for record in work_folder.read_files_table()}
    file_ids, _ = rows_module.split_row_keys(keys)
    values, counts = np.unique(file_ids, return_counts=True)
    return [
        {"file_id": int(file_id), "corpus": corpus_of.get(int(file_id), "unknown"), "rows": int(count)}
        for file_id, count in zip(values, counts)
    ]


def run_export(pipeline: PipelineConfig, row_list: str) -> ExportSummary:
    """Write the two text files and the record of one row list."""
    work_folder = WorkFolder(pipeline.work_folder)
    wanted = rows_module.resolve_row_list(row_list, work_folder)
    if wanted.size == 0:
        raise ExportError(f"The row list '{row_list}' holds no rows: there is nothing to export.")
    selection = rows_per_shard(work_folder, wanted)

    record_path = work_folder.export_record(row_list)
    if os.path.exists(record_path):
        os.remove(record_path)  # the files are replaced from here on: no record until both are whole again
    source_path = work_folder.export_text(row_list, pipeline.source_language)
    target_path = work_folder.export_text(row_list, pipeline.target_language)
    source_checksum = write_side(work_folder, pipeline.source_language, selection, source_path)
    target_checksum = write_side(work_folder, pipeline.target_language, selection, target_path)

    record = {
        "row_list": row_list,
        "row_list_digest": row_list_digest(wanted),
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_rev": git_revision(),
        "rows": int(wanted.size),
        "files": {
            "source": {"name": os.path.basename(source_path), "sha256": source_checksum},
            "target": {"name": os.path.basename(target_path), "sha256": target_checksum},
        },
        "rows_per_corpus": rows_per_corpus(work_folder, wanted),
    }
    atomic_write_text(record_path, yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
    return ExportSummary(row_list, int(wanted.size), source_path, target_path, record_path)


def read_export_records(work_folder: WorkFolder) -> List[Tuple[str, Optional[dict]]]:
    """Every export folder of a work folder with its ``export.yaml``, or None when the export did not finish."""
    if not os.path.isdir(work_folder.exports_dir):
        return []
    records = []
    for folder in sorted(os.listdir(work_folder.exports_dir)):
        path = os.path.join(work_folder.exports_dir, folder)
        if not os.path.isdir(path):
            continue
        record_path = os.path.join(path, EXPORT_RECORD_NAME)
        if not os.path.isfile(record_path):
            records.append((path, None))
            continue
        with open(record_path, encoding="utf-8") as handle:
            records.append((path, yaml.safe_load(handle)))
    return records


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.export <pipeline yaml> <row list> [--sample]``."""
    parser = command_parser("export")
    parser.add_argument("row_list")

    def run(pipeline: PipelineConfig, options) -> None:
        check_row_list_name(options.row_list, pipeline.steps, "export")
        summary = run_export(pipeline, options.row_list)
        save_resolved(pipeline)
        print(f"Export of '{summary.row_list}' of pipeline '{pipeline.name}': {summary.rows:,} rows")
        print(f"  source: {summary.source_path}")
        print(f"  target: {summary.target_path}")
        print(f"  record: {summary.record_path}")

    return run_command("export", parser, arguments, run)


if __name__ == "__main__":
    sys.exit(main())
