"""Rows whose text is equal to an earlier row's, or to a held-out line
(features/17_dataset_preprocessing, plan §4; evidence 3.2 and A5).

For each row the step stores, per comparison, how many rows before it have the same text: of the
pair, the source or the target, each as ``exact``, ``normalised`` or ``loose`` text. The first row
of a group of equal texts has 0. De-duplication is then an ordinary condition on a column
(``pair_exact_earlier_copies`` at most 0 keeps one row of every exact pair), which the report page
shows with a control per comparison. It also stores whether a side equals a line of the held-out
(dev or test) files, and the nine hashes the counts were made from.

"Before" is the order of the data: the order of ``files:`` in the pipeline yaml. Copies are counted
among the rows of the step's ``input:`` (with ``dataset_selection/selected``: the selected datasets),
so the step reads every shard of them once; it is one task. The counts of every row depend on that
row list: the step notes which one it counted among and refuses to go on with another. It needs no
model and runs in the shared CPU environment. See README.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write_json
from dataset_preprocessing.core.filtering import row_list_digest
from dataset_preprocessing.core.step import Column, ShardRows, Step, StepError
from dataset_preprocessing.core.store import WorkFolder

if TYPE_CHECKING:
    from dataset_preprocessing.core.report import CorpusIndex, ReportContext, ReportSection

STEP_SETTINGS = {"heldout_files": []}  # [source file, target file] pairs under the pipeline's heldout_dir
FILTER_SETTINGS = {}
FINGERPRINT_SETTINGS = ["heldout_files"]

MATCHES = ("pair", "source", "target")  # which text is compared
TEXT_LEVELS = ("exact", "normalised", "loose")  # how it is compared
PAIR_SEPARATOR = "\n"  # a pair is hashed as the source, a line break, the target; no side holds a line break

COUNTED_ROWS_FILE = "counted_rows.json"  # in the step's folder: the row list the stored counts were made among

_TEXT_LEVEL_MEANINGS = {
    "exact": "the text as it is",
    "normalised": "character width, spacing and case ignored",
    "loose": "also ignoring which digits, and all punctuation, symbols and spaces",
}


# ----------------------------------------------------------------------------------------------
# Text levels and the hash
# ----------------------------------------------------------------------------------------------


class _LooseCharacters(dict):
    """For ``str.translate``: a digit becomes 0; punctuation, symbols, separators and control characters go."""

    def __missing__(self, code_point: int) -> Any:
        category = unicodedata.category(chr(code_point))
        if category == "Nd":
            replacement: Any = "0"
        elif category[0] in "PSZC":  # punctuation, symbols, separators (spaces), control and format characters
            replacement = None
        else:
            replacement = code_point
        self[code_point] = replacement
        return replacement


_LOOSE_CHARACTERS = _LooseCharacters()


def normalised_text(text: str) -> str:
    """Unicode NFKC, every run of whitespace as one space and none at the ends, case folded."""
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def loose_text(text: str) -> str:
    """The normalised text with every digit replaced by 0 and punctuation, symbols, control characters and whitespace removed.

    This is the cc_net normalisation that text-dedup ships, plus the removal of whitespace, which
    neither Japanese nor Chinese uses between words. Numbers written in kanji are ordinary
    characters and stay as they are.
    """
    return normalised_text(text).translate(_LOOSE_CHARACTERS)


def text_levels(text: str) -> Tuple[str, str, str]:
    """One side at the three levels, in the order of ``TEXT_LEVELS``."""
    normalised = normalised_text(text)
    return text, normalised, normalised.translate(_LOOSE_CHARACTERS)


def text_hash(text: str) -> int:
    """A 64-bit hash of a text that is the same on every machine and in every run.

    The first 8 bytes of BLAKE2b over the UTF-8 text, read as a big-endian whole number. Python's own
    ``hash`` differs from process to process, so it cannot be stored.
    """
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def hash_column(match: str, text: str) -> str:
    """The column that holds the hash of one comparison: ``pair_exact``, ``source_loose``, ..."""
    return f"{match}_{text}"


def earlier_copies_column(match: str, text: str) -> str:
    """The column that holds how many earlier rows have the same text: ``pair_exact_earlier_copies``, ..."""
    return f"{match}_{text}_earlier_copies"


def heldout_column(text: str) -> str:
    """The column that says whether a side equals a held-out line: ``equals_heldout_exact``, ..."""
    return f"equals_heldout_{text}"


def hashes_of_rows(source: Sequence[str], target: Sequence[str]) -> Dict[str, np.ndarray]:
    """The nine hashes of every row: per hash column, one value per row."""
    values: Dict[str, List[int]] = {hash_column(match, text): [] for match in MATCHES for text in TEXT_LEVELS}
    for source_line, target_line in zip(source, target):
        for text, source_text, target_text in zip(TEXT_LEVELS, text_levels(source_line), text_levels(target_line)):
            values[hash_column("pair", text)].append(text_hash(source_text + PAIR_SEPARATOR + target_text))
            values[hash_column("source", text)].append(text_hash(source_text))
            values[hash_column("target", text)].append(text_hash(target_text))
    return {name: np.array(hashes, dtype=np.uint64) for name, hashes in values.items()}


# ----------------------------------------------------------------------------------------------
# Groups of rows with the same hash
# ----------------------------------------------------------------------------------------------


@dataclass
class Groups:
    """The rows of an array of hashes, grouped: rows with the same hash are one group.

    ``order`` lists the rows group after group, each group in the order of the rows. ``starts`` is
    where each group begins in ``order`` and ``sizes`` how many rows it has.
    """

    order: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray


def group_rows(hashes: np.ndarray) -> Groups:
    """Group rows by their hash, keeping the order of the rows inside each group."""
    order = np.argsort(hashes, kind="stable")
    in_order = hashes[order]
    is_start = np.ones(in_order.size, dtype=bool)
    is_start[1:] = in_order[1:] != in_order[:-1]
    starts = np.flatnonzero(is_start)
    return Groups(order=order, starts=starts, sizes=np.diff(np.append(starts, in_order.size)))


def earlier_copies(hashes: np.ndarray) -> np.ndarray:
    """Per row: how many rows before it have the same hash. 0 for the first row of every group."""
    groups = group_rows(hashes)
    counted = np.empty(hashes.size, dtype=np.int32)
    counted[groups.order] = np.arange(hashes.size) - np.repeat(groups.starts, groups.sizes)
    return counted


# ----------------------------------------------------------------------------------------------
# The step
# ----------------------------------------------------------------------------------------------


@dataclass
class AllRows:
    """The step's values for every row of its input, in the order of the data."""

    keys: np.ndarray
    by_key: np.ndarray  # the positions of the rows, sorted by their key
    columns: Dict[str, np.ndarray]

    def positions_of(self, keys: np.ndarray) -> np.ndarray:
        """Where the given rows are in the columns. Fails on a row that is not among them."""
        keys = np.asarray(keys, dtype=np.int64)
        if self.keys.size == 0:
            if keys.size:
                raise StepError("deduplicate: the step's input holds no rows.")
            return np.zeros(0, dtype=np.int64)
        in_sorted = np.minimum(np.searchsorted(self.keys, keys, sorter=self.by_key), self.keys.size - 1)
        positions = self.by_key[in_sorted]
        outside = int((self.keys[positions] != keys).sum())
        if outside:
            raise StepError(
                f"deduplicate: {outside:,} of the rows to compute are not rows of the step's input. Copies are counted "
                "among the input in the pipeline yaml, so the step cannot be launched with other rows (--rows)."
            )
        return positions


def read_lines(path: str) -> List[str]:
    """The lines of a text file, split on the line feed only, as the shards are."""
    with open(path, encoding="utf-8", newline="\n") as handle:
        lines = handle.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _columns() -> Dict[str, Column]:
    columns: Dict[str, Column] = {}
    for match in MATCHES:
        for text in TEXT_LEVELS:
            columns[earlier_copies_column(match, text)] = Column(
                "int32", f"rows before this one with the same {match}, as {text} text ({_TEXT_LEVEL_MEANINGS[text]}); 0 for the first"
            )
    for text in TEXT_LEVELS:
        columns[heldout_column(text)] = Column("bool", f"the source or the target equals a line of a held-out file, as {text} text")
    for match in MATCHES:
        for text in TEXT_LEVELS:
            columns[hash_column(match, text)] = Column("uint64", f"hash of the {match}, as {text} text", report=False)
    return columns


class DeduplicateStep(Step):
    """Per comparison: the rows before a row with the same text; whether a side equals a held-out line; the hashes."""

    columns = _columns()
    _all_rows: Optional[AllRows] = None  # made once per process, at the first compute call

    # -- the held-out files --------------------------------------------------------------------

    def heldout_file_pairs(self) -> List[Tuple[str, str]]:
        """The step's ``heldout_files`` as full paths. Fails on a setting that cannot be used."""
        file_pairs = []
        for file_pair in self.settings["heldout_files"]:
            if not isinstance(file_pair, list) or len(file_pair) != 2 or not all(isinstance(path, str) for path in file_pair):
                raise StepError(f"Step '{self.name}': heldout_files must list file pairs as [source file, target file], got {file_pair!r}.")
            if self.pipeline.heldout_dir is None:
                raise StepError(f"Step '{self.name}': heldout_files needs 'heldout_dir' in the pipeline yaml, the folder the files are under.")
            file_pairs.append((os.path.join(self.pipeline.heldout_dir, file_pair[0]), os.path.join(self.pipeline.heldout_dir, file_pair[1])))
        return file_pairs

    def check_compute(self) -> None:
        """Before the compute's jobs are submitted: the held-out files exist, and the stored counts were made among the input."""
        for file_pair in self.heldout_file_pairs():
            for path in file_pair:
                if not os.path.isfile(path):
                    raise StepError(f"Step '{self.name}': there is no held-out file {path}.")
        self.input_rows()

    # -- the rows the copies are counted among -----------------------------------------------------

    def input_rows(self, note: bool = False) -> np.ndarray:
        """The rows of the step's ``input:`` (sorted keys), after checking that the stored counts were made among them.

        A count says how many rows of the input come before a row with the same text, so every stored
        count belongs to one row list. ``counted_rows.json`` in the step's folder names it. When the
        input is another row list now (the selection of datasets was changed and its filter run
        again), the stored counts no longer hold and the step stops. ``note``: write the file when it
        is not there (a job does; the check before a launch does not).
        """
        work_folder = WorkFolder(self.pipeline.work_folder)
        keys = rows_module.resolve_row_list(self.config.input, work_folder)
        digest = row_list_digest(keys)
        record_path = os.path.join(work_folder.step_dir(self.name), COUNTED_ROWS_FILE)
        if os.path.isfile(record_path):
            with open(record_path, encoding="utf-8") as handle:
                counted_digest = json.load(handle)["digest"]
        elif any(os.path.isfile(work_folder.marker(self.name, shard)) for shard in work_folder.shard_indices()):
            # Values without the file: stored before 2026-12-17, when copies were counted among all ingested rows.
            counted_digest = row_list_digest(work_folder.all_row_keys())
        else:
            counted_digest = None
        if counted_digest is not None and counted_digest != digest:
            raise StepError(
                f"Step '{self.name}': its stored counts were made among other rows than its input "
                f"({', '.join(self.config.input)}) holds now: {keys.size:,} rows. A count depends on every row of the "
                f"input, so the stored values cannot be added to. Remove {work_folder.step_dir(self.name)} "
                "(the step's columns and its filters' row lists), then compute the step and run its filters again."
            )
        if note and not os.path.isfile(record_path):
            atomic_write_json(record_path, {"input": list(self.config.input), "rows": int(keys.size), "digest": digest})
        return keys

    def heldout_hashes(self) -> Dict[str, Dict[str, np.ndarray]]:
        """The lines of the held-out files as sorted hashes: per side (``source``, ``target``) and text level.

        A line that is empty at a level (at ``exact``: whitespace only) is left out there, so it
        equals no row.
        """
        found: Dict[str, Dict[str, List[int]]] = {side: {text: [] for text in TEXT_LEVELS} for side in ("source", "target")}
        for file_pair in self.heldout_file_pairs():
            for side, path in zip(("source", "target"), file_pair):
                for line in read_lines(path):
                    for text, line_text in zip(TEXT_LEVELS, text_levels(line)):
                        if line_text.strip():
                            found[side][text].append(text_hash(line_text))
        return {side: {text: np.unique(np.array(hashes, dtype=np.uint64)) for text, hashes in of_side.items()} for side, of_side in found.items()}

    # -- pass 1 --------------------------------------------------------------------------------

    def all_rows(self) -> AllRows:
        """Hash every row of the step's input and count its earlier copies among them. Done once per process: minutes for 27 million rows."""
        if self._all_rows is not None:
            return self._all_rows
        work_folder = WorkFolder(self.pipeline.work_folder)
        input_keys = self.input_rows(note=True)
        key_parts: List[np.ndarray] = []
        hash_parts: Dict[str, List[np.ndarray]] = {hash_column(match, text): [] for match in MATCHES for text in TEXT_LEVELS}
        for shard in work_folder.shard_indices():  # in the order of the data
            shard_keys = work_folder.read_shard_rows(shard)
            in_input = rows_module.contains(input_keys, shard_keys)
            if not in_input.any():
                continue
            positions = np.flatnonzero(in_input)
            source = work_folder.read_shard_text(shard, self.pipeline.source_language)
            target = work_folder.read_shard_text(shard, self.pipeline.target_language)
            key_parts.append(shard_keys[positions])
            hashes = hashes_of_rows([source[position] for position in positions], [target[position] for position in positions])
            for name, values in hashes.items():
                hash_parts[name].append(values)
        keys = np.concatenate(key_parts) if key_parts else np.zeros(0, dtype=np.int64)
        columns: Dict[str, np.ndarray] = {
            name: np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64) for name, parts in hash_parts.items()
        }
        for match in MATCHES:
            for text in TEXT_LEVELS:
                columns[earlier_copies_column(match, text)] = earlier_copies(columns[hash_column(match, text)])
        heldout = self.heldout_hashes()
        for text in TEXT_LEVELS:
            columns[heldout_column(text)] = np.isin(columns[hash_column("source", text)], heldout["source"][text]) | np.isin(
                columns[hash_column("target", text)], heldout["target"][text]
            )
        self._all_rows = AllRows(keys=keys, by_key=np.argsort(keys, kind="stable"), columns=columns)
        return self._all_rows

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        every = self.all_rows()
        positions = every.positions_of(rows.keys)
        return {name: every.columns[name][positions] for name in self.columns}

    # -- report --------------------------------------------------------------------------------

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """The exact pairs that datasets share: the one thing the page's controls cannot show."""
        from dataset_preprocessing.core.report import CorpusIndex, ReportSection, html_table
        from dataset_preprocessing.core.store import load_table

        name = self.column_name(hash_column("pair", "exact"))
        table = load_table(context.pipeline, [name], rows=context.table.keys)
        hashed = table.present[name]
        if not hashed.any():
            return []
        shared = _shared_between_datasets(group_rows(table.columns[name][hashed]), CorpusIndex.of_table(table).select(hashed))
        headers = ["dataset", "other dataset (the same one: pairs that occur in it more than once)", "different exact pairs in both"]
        lines = [[one["dataset"], one["other_dataset"], one["different_exact_pairs"]] for one in shared]
        return [ReportSection("Exact pairs that datasets share", html_table(headers, lines, text_columns=(0, 1)), {"pairs": shared})]


def _shared_between_datasets(groups: Groups, corpus: "CorpusIndex") -> List[Dict[str, Any]]:
    """For every two datasets: how many different texts occur in both. For one dataset: how many occur in it more than once."""
    datasets = len(corpus.names)
    several = np.flatnonzero(groups.sizes > 1)
    if several.size == 0:
        return []
    in_several = np.repeat(groups.sizes > 1, groups.sizes)  # per entry of the order: its group has several rows
    renumbered = np.repeat(np.arange(several.size), groups.sizes[several])
    rows_per_dataset = np.bincount(
        renumbered * datasets + corpus.codes[groups.order[in_several]], minlength=several.size * datasets
    ).reshape(several.size, datasets)
    occurs = (rows_per_dataset > 0).astype(np.int64)
    in_both = occurs.T @ occurs
    more_than_once = (rows_per_dataset > 1).sum(axis=0)
    found = []
    for first in range(datasets):
        if more_than_once[first]:
            found.append({"dataset": corpus.names[first], "other_dataset": corpus.names[first], "different_exact_pairs": int(more_than_once[first])})
        for second in range(first + 1, datasets):
            if in_both[first, second]:
                found.append({"dataset": corpus.names[first], "other_dataset": corpus.names[second], "different_exact_pairs": int(in_both[first, second])})
    return sorted(found, key=lambda one: -one["different_exact_pairs"])
