"""Ingest: copy the raw corpus files into shards (features/17_dataset_preprocessing, plan §3).

Run once per pipeline, as one CPU job:

    python -m dataset_preprocessing.core.ingest <pipeline yaml> [--sample]     (or SAMPLE=1)

It reads every file pair the pipeline yaml lists, in the yaml's order, and writes

    shards/shard-00000.<source language>  .<target language>   the text, unchanged
    shards/shard-00000.parquet                                   file_id and line of each row
    shards/files.tsv                                             what each file_id is
    shards/manifest.json                                         sizes, times, counts, shard layout

A row id is ``(file_id, line)`` with the line counted from 1 in the raw file. Lines are split on the
line feed only, so a carriage return inside a sentence cannot shift the alignment of the two sides.

It stops, before writing anything, on a file in the raw folder that the yaml neither lists nor
ignores, on a listed file that is absent, and on a pair whose two sides have different line counts.
It refuses to run over an existing ingest. A pair with no lines is skipped and reported.

With ``SAMPLE=1`` it takes a random set of line numbers per file (the same on both sides, in file
order), so a sampled row keeps the row id it has in the full data.
"""

from __future__ import annotations

import datetime
import fnmatch
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write_bytes, atomic_write_json
from dataset_preprocessing.core.config import ConfigError, CorpusFile, PipelineConfig, load_pipeline, save_resolved
from dataset_preprocessing.core.store import CorpusFileRecord, WorkFolder

SHARD_COUNT_WARNING = 2000  # above this, the work folder passes about 40,000 files once the steps have run
_READ_BLOCK = 16 * 1024 * 1024


class IngestError(Exception):
    """The raw folder does not match the pipeline yaml, or an ingest is already there."""


@dataclass(frozen=True)
class IngestSummary:
    """What an ingest did. Counts only: it holds no text."""

    rows: int
    shards: int
    rows_per_corpus: Dict[str, int]
    skipped_empty: Tuple[str, ...]
    warnings: Tuple[str, ...]


def count_lines(path: str) -> int:
    """The number of lines of a file, where only the line feed ends a line.

    A last line without a line feed counts as a line; an empty file has none.
    """
    lines, last_byte = 0, b""
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_READ_BLOCK)
            if not block:
                break
            lines += block.count(b"\n")
            last_byte = block[-1:]
    return lines + (1 if last_byte not in (b"", b"\n") else 0)


def sampled_lines(lines: int, file_id: int, fraction: float, minimum_rows: int, seed: int) -> List[int]:
    """The line numbers (from 1, increasing) that the sample takes from a file of ``lines`` lines.

    ``fraction`` of the lines, but at least ``minimum_rows`` (or all of them in a smaller file). The
    choice depends only on the seed, the file id and the line count, so both sides of a pair, a
    rerun and another machine pick the same lines.
    """
    wanted = min(lines, max(minimum_rows, math.ceil(fraction * lines)))
    generator = random.Random(f"{seed}:{file_id}")
    return sorted(generator.sample(range(1, lines + 1), wanted))


def _selected_lines(path: str, wanted: Optional[Sequence[int]]) -> Iterator[Tuple[int, bytes]]:
    """Yield ``(line number, line without its line feed)`` for the wanted lines of a file, or for all."""
    position = 0
    with open(path, "rb") as handle:  # in binary mode a line ends at the line feed and nowhere else
        for number, line in enumerate(handle, start=1):
            if wanted is not None:
                if position == len(wanted):
                    return
                if number != wanted[position]:
                    continue
                position += 1
            yield number, line[:-1] if line.endswith(b"\n") else line


def check_raw_folder(pipeline: PipelineConfig) -> None:
    """Stop unless the raw folder holds exactly the listed files plus those the yaml ignores."""
    if not os.path.isdir(pipeline.raw_dir):
        raise IngestError(f"The raw folder {pipeline.raw_dir} does not exist.")
    present = set(os.listdir(pipeline.raw_dir))
    listed = {name for corpus_file in pipeline.files for name in (corpus_file.source, corpus_file.target)}
    absent = sorted(listed - present)
    if absent:
        raise IngestError(f"Listed in the pipeline yaml but not in {pipeline.raw_dir}: {', '.join(absent)}.")
    unlisted = sorted(
        name
        for name in present - listed
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in pipeline.ignore)
    )
    if unlisted:
        raise IngestError(
            f"In {pipeline.raw_dir} but neither listed under 'files:' nor matched by 'ignore:' in the "
            f"pipeline yaml: {', '.join(unlisted)}. List each file pair with a new file_id, or ignore it."
        )


def count_file_pairs(pipeline: PipelineConfig) -> Dict[int, int]:
    """The line count of every listed pair, by file id. Stops if the two sides of a pair differ."""
    counts = {}
    for corpus_file in pipeline.files:
        source_lines = count_lines(os.path.join(pipeline.raw_dir, corpus_file.source))
        target_lines = count_lines(os.path.join(pipeline.raw_dir, corpus_file.target))
        if source_lines != target_lines:
            raise IngestError(
                f"Corpus '{corpus_file.corpus}': {corpus_file.source} has {source_lines} lines and "
                f"{corpus_file.target} has {target_lines}. The two sides must be line-aligned."
            )
        counts[corpus_file.file_id] = source_lines
    return counts


def _file_facts(pipeline: PipelineConfig, corpus_file: CorpusFile, lines: int, rows_ingested: int) -> dict:
    """What the manifest records about one raw file pair."""
    facts = {"file_id": corpus_file.file_id, "corpus": corpus_file.corpus, "lines": lines, "rows_ingested": rows_ingested}
    for side in ("source", "target"):
        name = getattr(corpus_file, side)
        status = os.stat(os.path.join(pipeline.raw_dir, name))
        facts[side] = {"name": name, "bytes": status.st_size, "mtime": status.st_mtime}
    return facts


class _ShardWriter:
    """Collects rows and writes a shard each time ``shard_size`` of them have arrived."""

    def __init__(self, work_folder: WorkFolder, pipeline: PipelineConfig) -> None:
        self.work_folder = work_folder
        self.pipeline = pipeline
        self.layout: List[dict] = []
        self._keys: List[int] = []
        self._source: List[bytes] = []
        self._target: List[bytes] = []

    def add(self, key: int, source: bytes, target: bytes) -> None:
        self._keys.append(key)
        self._source.append(source)
        self._target.append(target)
        if len(self._keys) == self.pipeline.shard_size:
            self.flush()

    def flush(self) -> None:
        """Write the rows collected so far as the next shard (nothing, if there are none)."""
        if not self._keys:
            return
        shard = len(self.layout)
        keys = np.asarray(self._keys, dtype=np.int64)
        for language, lines in ((self.pipeline.source_language, self._source), (self.pipeline.target_language, self._target)):
            atomic_write_bytes(self.work_folder.shard_text(shard, language), b"".join(line + b"\n" for line in lines))
        self.work_folder.write_shard_rows(shard, keys)
        first_file_id, first_line = rows_module.split_row_keys(keys[:1])
        last_file_id, last_line = rows_module.split_row_keys(keys[-1:])
        self.layout.append(
            {
                "shard": shard,
                "rows": int(keys.size),
                "first_row": [int(first_file_id[0]), int(first_line[0])],
                "last_row": [int(last_file_id[0]), int(last_line[0])],
            }
        )
        self._keys, self._source, self._target = [], [], []


def check_can_ingest(pipeline: PipelineConfig) -> None:
    """The checks that cost nothing: no ingest is there already, and the raw folder matches the yaml.

    ``ingest`` runs them first; the launcher runs them before it submits the job.
    """
    work_folder = WorkFolder(pipeline.work_folder)
    if os.path.exists(work_folder.manifest):
        raise IngestError(
            f"Pipeline '{pipeline.name}' is already ingested ({work_folder.manifest} exists). Ingest runs "
            "once per pipeline: the shards fix every row's place. To start over, remove the work folder "
            f"{work_folder.root}."
        )
    if os.path.isdir(work_folder.shards_dir) and os.listdir(work_folder.shards_dir):
        raise IngestError(
            f"{work_folder.shards_dir} holds files but no manifest: an earlier ingest did not finish. "
            "Remove that folder and run the ingest again."
        )
    check_raw_folder(pipeline)


def ingest(pipeline: PipelineConfig) -> IngestSummary:
    """Copy the pipeline's raw files into shards in its work folder. See the module docstring."""
    work_folder = WorkFolder(pipeline.work_folder)
    check_can_ingest(pipeline)
    line_counts = count_file_pairs(pipeline)  # also checks that the sides are aligned, before anything is written

    writer = _ShardWriter(work_folder, pipeline)
    records, file_facts, rows_per_corpus, skipped_empty = [], [], {}, []
    for corpus_file in pipeline.files:
        lines = line_counts[corpus_file.file_id]
        wanted = None
        if pipeline.sample_active:
            sample = pipeline.sample
            wanted = sampled_lines(lines, corpus_file.file_id, sample.fraction, sample.minimum_rows_per_corpus, sample.seed)
        rows_ingested = 0
        first_key = int(rows_module.row_keys(corpus_file.file_id, 1)) - 1  # the key of line n is first_key + n
        if lines == 0:
            skipped_empty.append(corpus_file.corpus)
        else:
            rows_module.row_keys(corpus_file.file_id, lines)  # fails here if the file has too many lines for an id
            source_lines = _selected_lines(os.path.join(pipeline.raw_dir, corpus_file.source), wanted)
            target_lines = _selected_lines(os.path.join(pipeline.raw_dir, corpus_file.target), wanted)
            for (number, source), (_, target) in zip(source_lines, target_lines):
                for side, name, text in (("source", corpus_file.source, source), ("target", corpus_file.target, target)):
                    try:
                        text.decode("utf-8")
                    except UnicodeDecodeError as error:
                        raise IngestError(
                            f"{name}, line {number} is not valid UTF-8 ({error.reason} at byte {error.start}). "
                            "Text is never rewritten, so the ingest stops here."
                        ) from error
                writer.add(first_key + number, source, target)
                rows_ingested += 1
        rows_per_corpus[corpus_file.corpus] = rows_ingested
        records.append(CorpusFileRecord(corpus_file.file_id, corpus_file.corpus, corpus_file.source, corpus_file.target, lines))
        file_facts.append(_file_facts(pipeline, corpus_file, lines, rows_ingested))
    writer.flush()

    warnings = []
    if len(writer.layout) > SHARD_COUNT_WARNING:
        warnings.append(
            f"{len(writer.layout)} shards: with three files per shard here and two more per step, the work "
            f"folder will hold tens of thousands of files. A larger shard_size (now {pipeline.shard_size}) avoids that."
        )
    work_folder.write_files_table(records)
    total_rows = sum(rows_per_corpus.values())
    manifest = {
        "pipeline": pipeline.name,
        "raw_dir": pipeline.raw_dir,
        "source_language": pipeline.source_language,
        "target_language": pipeline.target_language,
        "sample": None if not pipeline.sample_active else {
            "fraction": pipeline.sample.fraction,
            "minimum_rows_per_corpus": pipeline.sample.minimum_rows_per_corpus,
            "seed": pipeline.sample.seed,
        },
        "shard_size": pipeline.shard_size,
        "rows": total_rows,
        "ingested_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "files": file_facts,
        "shards": writer.layout,
    }
    atomic_write_json(work_folder.manifest, manifest)  # written last: its presence says the ingest finished
    return IngestSummary(
        rows=total_rows,
        shards=len(writer.layout),
        rows_per_corpus=rows_per_corpus,
        skipped_empty=tuple(skipped_empty),
        warnings=tuple(warnings),
    )


def read_manifest(work_folder: WorkFolder) -> dict:
    """The manifest of an ingested pipeline."""
    if not os.path.isfile(work_folder.manifest):
        raise IngestError(f"Nothing has been ingested into {work_folder.root} (no manifest).")
    with open(work_folder.manifest, encoding="utf-8") as handle:
        return json.load(handle)


def changed_raw_files(pipeline: PipelineConfig) -> List[str]:
    """Raw files whose size or modification time differs from when they were ingested, or that are gone.

    A row id names a line of a raw file, so a file that changed after the ingest makes the ids of its
    rows point at other text than the shards hold. ``status`` reports these.
    """
    manifest = read_manifest(WorkFolder(pipeline.work_folder))
    changed = []
    for facts in manifest["files"]:
        for side in ("source", "target"):
            path = os.path.join(manifest["raw_dir"], facts[side]["name"])
            if not os.path.isfile(path):
                changed.append(f"{facts[side]['name']}: no longer there")
                continue
            status = os.stat(path)
            if status.st_size != facts[side]["bytes"] or status.st_mtime != facts[side]["mtime"]:
                changed.append(f"{facts[side]['name']}: size or modification time changed since the ingest")
    return changed


def format_summary(pipeline: PipelineConfig, summary: IngestSummary) -> str:
    """The lines an ingest prints: counts per corpus, never text."""
    lines = [f"Ingested pipeline '{pipeline.name}' into {pipeline.work_folder}"]
    if pipeline.sample_active:
        lines.append(f"  sample: fraction {pipeline.sample.fraction}, at least {pipeline.sample.minimum_rows_per_corpus} rows per corpus")
    lines.append(f"  rows: {summary.rows:,}    shards: {summary.shards} of up to {pipeline.shard_size:,} rows")
    width = max(len(corpus) for corpus in summary.rows_per_corpus)
    for corpus, rows_ingested in summary.rows_per_corpus.items():
        note = "   (no lines: skipped)" if corpus in summary.skipped_empty else ""
        lines.append(f"  {corpus:<{width}}  {rows_ingested:>12,}{note}")
    lines.extend(f"  WARNING: {warning}" for warning in summary.warnings)
    return "\n".join(lines)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.ingest <pipeline yaml>``."""
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    sample = True if "--sample" in arguments else None  # None: SAMPLE=1 in the environment decides
    arguments = [argument for argument in arguments if argument != "--sample"]
    if len(arguments) != 1:
        print("Usage: python -m dataset_preprocessing.core.ingest <pipeline yaml> [--sample]   (or SAMPLE=1)", file=sys.stderr)
        return 2
    try:
        pipeline = load_pipeline(arguments[0], sample=sample)
        summary = ingest(pipeline)
    except (ConfigError, IngestError) as error:
        print(f"ingest: {error}", file=sys.stderr)
        return 1
    save_resolved(pipeline)
    print(format_summary(pipeline, summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
