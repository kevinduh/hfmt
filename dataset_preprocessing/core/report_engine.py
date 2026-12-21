"""Exact filtering on all rows, for the pages of the report server.

A step's page shows the step's columns, and those of the other steps that are chosen on it, lets
conditions be set on them and datasets (corpora) be selected, and shows what is kept and cut. This
module answers the page's questions on all rows of the pipeline, held in memory; nothing is sampled
and nothing is estimated:

    describe    the columns of the page, the stops of their sliders, the datasets, the steps that can
                be chosen, the row lists that can be looked at, the configured filters of the page's
                steps as conditions, and what the step's own report sections hold
    evaluate    rows kept and cut, in all and per dataset; per column the bars of its chart, each with
                all its rows, those the conditions on the OTHER columns keep, and those all conditions
                keep; what each condition does alone; the conditions as one filter per step
    rows        one page of the rows that are cut, kept, or cut by one column only, sorted by a column,
                with text
    bar         a few rows of one bar of a chart
    quantiles   the quantiles of a column among the rows that the conditions on other columns keep

Conditions are applied with the pipeline's own function (``filtering.passes_condition``), and a row
without a value in a column that has a condition is dropped, as a filter with ``missing: drop``
does. ``test_report_engine.py`` checks the kept rows against the pipeline's filter.

The rows a page is about are those of a row list: the input of one of its steps, or the input of
one of their filters, since a step has values for the rows of its input and for no others. A page
of several steps opens on the row list of the most restricted of them (``default_rows``). A row
list is a mask on all rows. A step's columns are read and binned once, when a page first shows
them (``ColumnStore``), and every page that shows them shares them.

The chart of a number follows the rows it shows. Every row is put once into one of about 4,000 fine
bins of equal width (whole numbers: of the same count of values) that cover all but the 0.01 % most
extreme values at each end, plus one bin below and one above. For each state the chart covers the
central 98 % of the rows that the conditions on the other columns keep, in up to 60 bars made of
whole fine bins, and two bars at the ends hold everything below and above it. So an outlier never
squeezes the chart, and when other conditions leave a narrower range, the chart zooms to it.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_preprocessing.core import filtering
from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.config import ALL_ROWS, DEFAULT_STEPS_DIR, PipelineConfig, PipelineError
from dataset_preprocessing.core.report import (
    LABELS_SHOWN,
    OTHER_VALUES,
    CorpusIndex,
    number_statistics,
    quantile_table,
)
from dataset_preprocessing.core.step import FLAG, LABEL, NUMBER, Step, load_step
from dataset_preprocessing.core.store import StoreError, Table, WorkFolder, load_table

ALL_VALUES_UP_TO = 2000  # a numeric column with at most this many distinct values offers every one of them as a threshold
GRID_POINTS = 200  # otherwise: evenly spaced candidate thresholds, before the extra ones in the tails
TAIL_SHARES = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3)  # extra candidates this far from each end
ROWS_LISTED = 200  # the most rows one request lists (one page of the table)
SORTED_IN_PART_UP_TO = 20_000  # a page this far into the rows is found without sorting them all; further pages sort all once
FINE_BINS = 4000  # the fine bins of a number, which the bars of its chart are made of
FINE_TAIL = 1e-4  # the fine bins leave out this share of the values at each end (they go to the bins below and above)
SHOWN_TAIL = 0.01  # a chart covers the rows that the other conditions keep but this share at each end
CHART_BARS = 60  # at most this many bars between the two at the ends
EXAMPLES_OF_A_BAR = 4
SEED = 0
EVALUATIONS_KEPT = 4  # the last few evaluated states are kept, so that the rows and bars of a state need no second pass
WORKERS = min(8, os.cpu_count() or 1)
SECTIONS_FILE = "sections.json"
ROW_LIST_SEPARATOR = ","  # between the names of an input that names several row lists


class EngineError(PipelineError):
    """A request the engine cannot answer: an unknown step, column, dataset or row list, or a step without values."""


# ----------------------------------------------------------------------------------------------
# Slider stops
# ----------------------------------------------------------------------------------------------


def candidate_thresholds(sorted_numbers: np.ndarray) -> np.ndarray:
    """The thresholds a slider can stop at.

    ``sorted_numbers`` are the column's values, sorted, without NaN. A column with up to
    ``ALL_VALUES_UP_TO`` distinct values (a length, a run) offers all of them; otherwise the
    candidates sit at evenly spaced ranks, with extra ones close to each end, where outlier cuts
    are made.
    """
    count = sorted_numbers.size
    if count == 0:
        return sorted_numbers
    first_of_each = np.concatenate(([True], sorted_numbers[1:] != sorted_numbers[:-1]))
    if int(first_of_each.sum()) <= ALL_VALUES_UP_TO:
        return sorted_numbers[first_of_each]
    shares = np.concatenate((np.linspace(0.0, 1.0, GRID_POINTS + 1), TAIL_SHARES, 1.0 - np.asarray(TAIL_SHARES)))
    return np.unique(sorted_numbers[np.round(shares * (count - 1)).astype(np.int64)])


def plain(value: Any) -> Any:
    """A value as JSON holds it. A float32 is written with the fewest digits that give it back exactly; NaN is None."""
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(str(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def plain_list(values: np.ndarray) -> List[Any]:
    if values.dtype.kind == "f":
        return [float(text) for text in values.astype(str)]
    return values.tolist()


# ----------------------------------------------------------------------------------------------
# The text of rows, by their position among all rows
# ----------------------------------------------------------------------------------------------


class TextIndex:
    """Reads single lines of the shard text files without reading the files whole.

    A row's position among all rows (ingest order) gives its shard and its line there. The start of
    every line of a shard file is found once, when a row of that shard is first asked for.
    """

    def __init__(self, pipeline: PipelineConfig) -> None:
        self.work_folder = WorkFolder(pipeline.work_folder)
        self.languages = (pipeline.source_language, pipeline.target_language)
        self.shards = self.work_folder.shard_indices()
        sizes = [pq.read_metadata(self.work_folder.shard_rows(shard)).num_rows for shard in self.shards]
        self.first_row = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        self._line_starts: Dict[Tuple[int, str], np.ndarray] = {}
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Whether the shard text is on this machine (a folder pulled without it has the row ids only)."""
        return bool(self.shards) and all(os.path.isfile(self.work_folder.shard_text(self.shards[0], language)) for language in self.languages)

    def _starts(self, shard_position: int, language: str) -> np.ndarray:
        key = (shard_position, language)
        with self._lock:
            found = self._line_starts.get(key)
        if found is None:
            path = self.work_folder.shard_text(self.shards[shard_position], language)
            if not os.path.isfile(path):
                raise StoreError(f"Shard {self.shards[shard_position]} has no text for '{language}' (no {path}).")
            line_feeds = np.flatnonzero(np.fromfile(path, dtype=np.uint8) == 10)  # lines end with a line feed only, as ingest wrote them
            rows = int(self.first_row[shard_position + 1] - self.first_row[shard_position])
            if line_feeds.size != rows:
                raise StoreError(f"{path} has {line_feeds.size:,} lines for {rows:,} rows.")
            found = np.concatenate(([0], line_feeds + 1)).astype(np.int64)
            with self._lock:
                self._line_starts[key] = found
        return found

    def text_of(self, positions: Sequence[int]) -> List[Tuple[str, str]]:
        """``(source, target)`` of the rows at the given positions among all rows."""
        texts = []
        for position in positions:
            shard_position = int(np.searchsorted(self.first_row, position, side="right")) - 1
            line = int(position - self.first_row[shard_position])
            sides = []
            for language in self.languages:
                starts = self._starts(shard_position, language)
                with open(self.work_folder.shard_text(self.shards[shard_position], language), "rb") as handle:
                    handle.seek(int(starts[line]))
                    sides.append(handle.read(int(starts[line + 1] - starts[line] - 1)).decode("utf-8"))
            texts.append((sides[0], sides[1]))
        return texts


# ----------------------------------------------------------------------------------------------
# The columns of a page
# ----------------------------------------------------------------------------------------------


@dataclass
class ColumnData:
    """One column of a page, for all rows of the pipeline.

    Every row is in one slot of the column, or in none (-1: no value, or a value that is not a
    number). A number's slots are its fine bins: 0 below the first edge, 1 to ``slots - 2`` between
    the edges, ``slots - 1`` above the last. A flag has the slots false and true, a label one per
    entry of ``labels``. The bars of a chart are made of whole slots.
    """

    name: str  # <step>.<column>
    step: str
    short: str
    description: str
    kind: str
    values: np.ndarray  # a number or a flag as stored; a label as its position in ``labels`` (-1: no value)
    present: np.ndarray
    usable: np.ndarray  # has a value, and for a number: one that is a number
    labels: List[str] = field(default_factory=list)
    named_labels: int = 0  # the labels that are values of the column; a last entry may stand for all other values
    grid: Optional[np.ndarray] = None  # the slider stops of a number
    fine_edges: Optional[np.ndarray] = None  # the edges of a number's fine bins
    minimum: Any = None  # a number's smallest and largest value
    maximum: Any = None
    slots: int = 0
    slot_of_row: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int16))


def fine_edges(sorted_numbers: np.ndarray) -> np.ndarray:
    """The edges of the fine bins of a number (``sorted_numbers``: its values, sorted, without NaN; not empty).

    They cover all but the ``FINE_TAIL`` most extreme values at each end, in ``FINE_BINS`` bins of
    equal width. Whole numbers get edges halfway between them, and every bin the same count of values.
    """
    count = sorted_numbers.size
    low = float(sorted_numbers[int(round(FINE_TAIL * (count - 1)))])
    high = float(sorted_numbers[int(round((1 - FINE_TAIL) * (count - 1)))])
    if low == high:
        low, high = float(sorted_numbers[0]), float(sorted_numbers[-1])
    if sorted_numbers.dtype.kind in "iu":
        low, high = math.floor(low), math.ceil(high)
        width = max(1, math.ceil((high - low + 1) / FINE_BINS))
        return np.arange(low - 0.5, high + 0.5 + width, width, dtype=np.float64)
    if low == high:
        low, high = low - 0.5, high + 0.5
    return np.linspace(low, high, FINE_BINS + 1)


def _number_column(column: ColumnData) -> None:
    values = column.values
    column.usable = column.present & ~np.isnan(values) if values.dtype.kind == "f" else column.present
    numbers = np.sort(values[column.usable])
    column.grid = candidate_thresholds(numbers)
    if numbers.size == 0:
        column.fine_edges, column.slots = np.zeros(1), 2
        column.slot_of_row = np.full(values.size, -1, dtype=np.int16)
        return
    edges = fine_edges(numbers)
    column.fine_edges, column.slots = edges, edges.size + 1
    column.minimum, column.maximum = plain(numbers[0]), plain(numbers[-1])
    # As numpy's histogram counts: a value on an edge belongs to the bin that starts there, the last edge to the last bin.
    slot = np.searchsorted(edges, values, side="right")
    slot[values == edges[-1]] = edges.size - 1
    slot[~column.usable] = -1
    column.slot_of_row = slot.astype(np.int16)


def _flag_column(column: ColumnData) -> None:
    column.values = column.values.astype(bool)
    column.usable, column.slots = column.present, 2
    column.slot_of_row = np.where(column.present, column.values.astype(np.int16), np.int16(-1))


def _label_column(column: ColumnData) -> None:
    """Labels become positions: the most frequent values by name, and every other value together as one last entry."""
    with_value = pc.fill_null(pa.array(column.values[column.present], type=pa.string(), from_pandas=True), "None").dictionary_encode()
    names = np.array(with_value.dictionary.to_pylist(), dtype=object)
    codes = with_value.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    counts = np.bincount(codes, minlength=names.size)
    order = np.lexsort((names.astype(str), -counts))
    named = order[:LABELS_SHOWN]
    column.labels = [str(names[index]) for index in named]
    column.named_labels = int(named.size)
    position_of = np.full(names.size, len(column.labels), dtype=np.int32)  # every value that is not named: the last entry
    position_of[named] = np.arange(named.size)
    if names.size > named.size:
        column.labels.append(OTHER_VALUES)
    positions = np.full(column.present.size, -1, dtype=np.int32)
    positions[column.present] = position_of[codes]
    column.values, column.usable, column.slots = positions, column.present, len(column.labels)
    column.slot_of_row = positions.astype(np.int16)


def shown_slots(basis: np.ndarray) -> Tuple[int, int]:
    """The first and last fine bin a number's chart covers: the central ``1 - 2 * SHOWN_TAIL`` of ``basis``.

    ``basis``: rows per slot (the bin below, the fine bins, the bin above). The two end bins are never
    covered; they become the bars at the ends.
    """
    inside = basis.size - 2
    total = int(basis.sum())
    if total == 0:
        return 1, inside
    cumulative = np.cumsum(basis)
    first = max(1, int(np.searchsorted(cumulative, total * SHOWN_TAIL, side="right")))
    last = min(inside, int(np.searchsorted(cumulative, total * (1 - SHOWN_TAIL), side="left")))
    if first > last:  # nearly every row lies below or above the fine bins
        return 1, inside
    return first, last


def chart_bars(column: ColumnData, every: np.ndarray, kept_by_others: np.ndarray, kept: np.ndarray) -> List[Dict[str, Any]]:
    """The bars of a column's chart, from rows per slot: all rows, those the other conditions keep, those all keep.

    A number gets up to ``CHART_BARS`` bars of the same width over the central rows that the other
    conditions keep (or of all rows, when they keep none), and a bar at each end for the rest, when it
    holds any row. A flag or a label gets one bar per value.
    """
    def bar(kind: str, first: int, last: int, **described: Any) -> Dict[str, Any]:
        return {"kind": kind, **described, "slots": [first, last], "all": int(every[first:last + 1].sum()),
                "kept_by_others": int(kept_by_others[first:last + 1].sum()), "kept": int(kept[first:last + 1].sum())}

    if column.kind == FLAG:
        return [bar("value", slot, slot, label=label) for slot, label in enumerate(("false", "true"))]
    if column.kind == LABEL:
        return [bar("value", slot, slot, label=label) for slot, label in enumerate(column.labels)]
    if column.minimum is None:
        return []
    edges = column.fine_edges
    first, last = shown_slots(kept_by_others if kept_by_others.sum() else every)
    inside = edges.size - 1  # the last fine bin
    group = math.ceil((last - first + 1) / CHART_BARS)  # fine bins per bar: every bar the same width
    count = math.ceil((last - first + 1) / group)
    if first + count * group - 1 > inside:  # the bars would run past the fine bins: start them earlier,
        first = max(1, inside - count * group + 1)
        count = min(count, (inside - first + 1) // group)  # or leave what does not fill a bar to the bar at the end
    last = first + count * group - 1
    bars = []
    if every[:first].sum():
        bars.append(bar("below", 0, first - 1, **{"from": column.minimum, "to": float(edges[first - 1])}))
    for start in range(first, last + 1, group):
        end = min(start + group - 1, last)
        bars.append(bar("range", start, end, **{"from": float(edges[start - 1]), "to": float(edges[end])}))
    if every[last + 1:].sum():
        bars.append(bar("above", last + 1, column.slots - 1, **{"from": float(edges[last]), "to": column.maximum}))
    return bars


@dataclass
class Population:
    """The rows a page is about: those of a row list. Counts that do not depend on the conditions are made once."""

    name: str
    mask: Optional[np.ndarray]  # None: every row
    rows_per_corpus: np.ndarray
    slots_per_corpus: Dict[str, np.ndarray]  # column -> corpora x slots: the rows of every slot
    with_value_per_corpus: Dict[str, np.ndarray]


@dataclass
class Evaluation:
    """What the conditions of one state do, kept so that the rows and bars of the same state need no second pass."""

    population: Population
    selected: np.ndarray  # per corpus
    base: Optional[np.ndarray]  # the rows of the population in the selected datasets; None: every row
    rows: int
    conditions: Dict[str, List[Tuple[str, Any]]]  # column -> its conditions (operator, value)
    fails: Dict[str, np.ndarray]  # column -> for every row, whether it fails that column's conditions
    cut_index: np.ndarray  # the positions of the rows of base that fail a condition
    cut_failures: np.ndarray  # for each of them, how many columns' conditions it fails
    orders: Dict[Tuple[Any, ...], np.ndarray] = field(default_factory=dict)  # the full sort order of a kind of rows, once it was needed

    def cut_by_others(self, column: str) -> np.ndarray:
        """Among ``cut_index``: the rows that a condition on another column cuts."""
        if column not in self.fails:
            return np.ones(self.cut_index.size, dtype=bool)
        fails_this = self.fails[column][self.cut_index]
        return (self.cut_failures >= 2) | ~fails_this

    def only_cut_by(self, column: str) -> np.ndarray:
        """Among ``cut_index``: the rows that only this column's conditions cut."""
        if column not in self.fails:
            return np.zeros(self.cut_index.size, dtype=bool)
        return (self.cut_failures == 1) & self.fails[column][self.cut_index]


@dataclass
class RowList:
    """The rows of a row list among all rows."""

    name: str
    mask: Optional[np.ndarray]  # None: every row
    rows_per_corpus: np.ndarray


class ColumnStore:
    """The columns of a pipeline's steps for all rows, prepared for the pages and shared by them.

    Reading and binning a step's columns takes seconds on 27 million rows, so it is done once per
    step: the first page that shows a column of a step reads all the columns that step shows in
    reports, and they stay in memory. What does not depend on the conditions is counted once per
    row list and column.
    """

    def __init__(self, pipeline: PipelineConfig, steps_dir: str = DEFAULT_STEPS_DIR) -> None:
        self.pipeline = pipeline
        self.work_folder = WorkFolder(pipeline.work_folder)
        self.steps: Dict[str, Step] = {config.name: load_step(config, pipeline, steps_dir) for config in pipeline.steps}
        # The rows of the pipeline, in ingest order: set when the first column is read.
        self.keys: Optional[np.ndarray] = None
        self.file_id: Optional[np.ndarray] = None
        self.line: Optional[np.ndarray] = None
        self.corpora: List[str] = []
        self.codes: Optional[np.ndarray] = None
        self.size = 0
        self._columns: Dict[str, Optional[ColumnData]] = {}  # <step>.<column> -> its data, or None when no row has a value
        self._row_lists: Dict[str, RowList] = {}
        self._counts: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
        self._text: Optional[TextIndex] = None
        self._lock = threading.RLock()

    @property
    def text(self) -> TextIndex:
        with self._lock:
            if self._text is None:
                self._text = TextIndex(self.pipeline)
            return self._text

    def column(self, name: str) -> Optional[ColumnData]:
        """A declared column ``<step>.<column>`` for all rows, or None when no row has a value in it.

        The first request for a column that its step shows in reports reads all of those.
        """
        with self._lock:
            if name not in self._columns:
                shown = self.steps[name.partition(".")[0]].report_columns()
                self._read([one for one in (shown if name in shown else [name]) if one not in self._columns])
            return self._columns[name]

    def _read(self, names: Sequence[str]) -> None:
        """Read columns from the work folder and prepare them: a number's fine bins and slider stops, a label's values."""
        table: Table = load_table(self.pipeline, names)
        if len(table) == 0:
            raise EngineError(f"Nothing has been ingested into {self.pipeline.work_folder}.")
        if self.keys is None:
            corpus_index = CorpusIndex.of_table(table)
            self.corpora, self.codes = corpus_index.names, corpus_index.codes.astype(np.int32)
            self.keys, self.file_id, self.line, self.size = table.keys, table.file_id, table.line, len(table)
        elif not np.array_equal(table.keys, self.keys):
            raise EngineError(f"The rows in {self.pipeline.work_folder} are not those the server read before. Start the server again.")
        read: Dict[str, Optional[ColumnData]] = {}
        for name in names:
            owner, _, short = name.partition(".")
            declared = self.steps[owner].columns[short]
            has_values = bool(table.present[name].any())
            read[name] = ColumnData(
                name, owner, short, declared.description, declared.kind, table.columns[name], table.present[name], table.present[name]
            ) if has_values else None
        prepare = {NUMBER: _number_column, FLAG: _flag_column, LABEL: _label_column}
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:  # sorting and binning: numpy releases the GIL
            list(pool.map(lambda column: prepare[column.kind](column), [column for column in read.values() if column is not None]))
        self._columns.update(read)

    def row_list(self, name: str) -> RowList:
        """The rows of a row list as a mask on all rows, with its rows per corpus."""
        with self._lock:
            found = self._row_lists.get(name)
        if found is not None:
            return found
        if name == ALL_ROWS:
            mask = None
        else:
            try:
                wanted = rows_module.resolve_row_list(name.split(ROW_LIST_SEPARATOR), self.work_folder)
            except rows_module.RowListError as error:
                raise EngineError(str(error)) from error
            mask = rows_module.contains(wanted, self.keys)
        codes = self.codes if mask is None else self.codes[mask]
        found = RowList(name, mask, np.bincount(codes, minlength=len(self.corpora)))
        with self._lock:
            self._row_lists[name] = found
        return found

    def rows_in(self, name: str) -> int:
        """How many rows a row list has. The list of one filter is counted from its file, without reading it."""
        path = None if ROW_LIST_SEPARATOR in name else rows_module.row_list_path(name, self.work_folder)
        if path is not None and os.path.isfile(path):
            return int(pq.read_metadata(path).num_rows)
        return int(self.row_list(name).rows_per_corpus.sum())

    def has_values(self, step: str) -> bool:
        """Whether a step has written values for any shard."""
        folder = os.path.join(self.work_folder.step_dir(step), "columns")
        return os.path.isdir(folder) and any(name.endswith(".parquet") for name in os.listdir(folder))

    def counts(self, row_list: RowList, column: ColumnData) -> Tuple[np.ndarray, np.ndarray]:
        """Of a row list's rows: those in every slot of a column per corpus (corpora x slots), and those with a value per corpus."""
        key = (row_list.name, column.name)
        with self._lock:
            found = self._counts.get(key)
        if found is not None:
            return found
        corpora, mask = len(self.corpora), row_list.mask
        codes = self.codes if mask is None else self.codes[mask]
        slot = column.slot_of_row if mask is None else column.slot_of_row[mask]
        width = column.slots + 1  # one more, in front, for the rows that are in no slot
        slots = np.bincount(codes * width + slot.astype(np.int64) + 1, minlength=corpora * width).reshape(corpora, width)[:, 1:]
        present = column.present if mask is None else column.present[mask]
        found = (slots, np.bincount(codes[present], minlength=corpora))
        with self._lock:
            self._counts[key] = found
        return found


class StepPage:
    """Everything behind the page of one step: its columns for all rows, and the answers to the page's requests.

    ``also`` names the other steps that are chosen on the page: their columns and their filters are
    on it too. The columns themselves are in a ``ColumnStore``. Pages of one server share it; a page
    made without one reads its own.
    """

    def __init__(
        self,
        pipeline: PipelineConfig,
        step_name: str,
        steps_dir: str = DEFAULT_STEPS_DIR,
        store: Optional[ColumnStore] = None,
        also: Sequence[str] = (),
    ) -> None:
        self.pipeline = pipeline
        self.work_folder = WorkFolder(pipeline.work_folder)
        names = [step.name for step in pipeline.steps]
        for name in (step_name, *also):
            if name not in names:
                raise EngineError(f"Pipeline '{pipeline.name}' has no step '{name}'. Its steps: {', '.join(names)}.")
        self.store = store if store is not None else ColumnStore(pipeline, steps_dir)
        self.steps: Dict[str, Step] = self.store.steps
        self.step = self.steps[step_name]
        # The steps of the page: its own, then the others that are chosen, in the pipeline's order.
        self.shown: List[Step] = [self.step] + [self.steps[name] for name in names if name in also and name != step_name]

        # The page's columns: those of its steps, and those of other steps that their filters use.
        wanted = [name for step in self.shown for name in step.report_columns()]
        for step in self.shown:
            if type(step).filter is not Step.filter:
                continue
            for filter_config in step.config.filters.values():
                for name in (step.column_name(condition.column) for condition in step.filter_conditions(filter_config)):
                    owner, _, short = name.partition(".")
                    if owner not in self.steps or short not in self.steps[owner].columns:
                        raise EngineError(f"A filter of step '{step.name}' names the column '{name}', which no step has.")
                    wanted.append(name)
        wanted = list(dict.fromkeys(wanted))
        found = {name: self.store.column(name) for name in wanted}
        self.columns: Dict[str, ColumnData] = {name: column for name, column in found.items() if column is not None}
        for step in self.shown:
            if not any(name.startswith(step.name + ".") for name in self.columns):
                raise EngineError(f"Step '{step.name}' of pipeline '{pipeline.name}' has no values yet. Run its compute first.")
        self.left_out_columns = [name for name in wanted if name not in self.columns]

        self.corpora: List[str] = self.store.corpora
        self.codes = self.store.codes
        self.keys, self.file_id, self.line = self.store.keys, self.store.file_id, self.store.line
        self.size = self.store.size
        self.text = self.store.text
        self._populations: Dict[str, Population] = {}
        self._evaluations: "OrderedDict[str, Evaluation]" = OrderedDict()
        self._lock = threading.Lock()

    # -- the rows a page is about ----------------------------------------------------------------

    def row_lists(self) -> List[str]:
        """The row lists a page can be about: the inputs of its steps, then the inputs of their filters.

        A step has values for the rows of its input and for no others, so no other row list is
        offered, and ``all`` is among them only when every step of the page was asked for all rows.
        A filter's input is offered when its row lists exist (the filters before it have been run).
        An input that names several row lists (the rows in every one) is written with commas.
        """
        inputs = [ROW_LIST_SEPARATOR.join(step.config.input) for step in self.shown]
        every_row = all(name == ALL_ROWS for name in inputs)
        found = list(dict.fromkeys(name for name in inputs if name != ALL_ROWS or every_row))
        for step in self.shown:
            for filter_config in step.config.filters.values():
                name = ROW_LIST_SEPARATOR.join(filter_config.input)
                if name in found or (name == ALL_ROWS and not every_row):
                    continue
                paths = [rows_module.row_list_path(one, self.work_folder) for one in filter_config.input]
                if all(path is None or os.path.isfile(path) for path in paths):
                    found.append(name)
        return found

    def default_rows(self) -> str:
        """The row list a page opens on: that of the most restricted of its steps.

        Each step has the row list its own page opens on: the input of its filters when they all
        have the same one, else the step's input. Of these, the page opens on the one with the
        fewest rows, so every step of the page has values for its rows.
        """
        offered = self.row_lists()
        candidates = []
        for step in self.shown:
            inputs = {ROW_LIST_SEPARATOR.join(filter_config.input) for filter_config in step.config.filters.values()}
            name = next(iter(inputs)) if len(inputs) == 1 else None
            if name not in offered:
                name = ROW_LIST_SEPARATOR.join(step.config.input)
            if name in offered and name not in candidates:
                candidates.append(name)
        return candidates[0] if len(candidates) == 1 else min(candidates, key=self.store.rows_in)

    def population(self, name: Optional[str]) -> Population:
        name = name or self.default_rows()
        with self._lock:
            found = self._populations.get(name)
        if found is not None:
            return found
        row_list = self.store.row_list(name)
        columns = list(self.columns.values())
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            counted = list(pool.map(lambda column: self.store.counts(row_list, column), columns))
        found = Population(
            name, row_list.mask, row_list.rows_per_corpus,
            {column.name: counts[0] for column, counts in zip(columns, counted)},
            {column.name: counts[1] for column, counts in zip(columns, counted)},
        )
        with self._lock:
            self._populations[name] = found
        return found

    # -- the configured filters, as conditions the page can show ----------------------------------

    def presets(self, population: Population) -> List[Dict[str, Any]]:
        """Every filter of the page's steps as ``{name, step, conditions, left_out}``.

        A condition is ``{column, at_least | at_most | equals | in}`` on a column of the page. A
        relative condition is turned into its threshold on the page's rows, by the filter's own
        rule. What the page cannot show is listed in ``left_out`` with the reason.
        """
        presets = []
        filters = [(step, filter_config) for step in self.shown for filter_config in step.config.filters.values()]
        for step, filter_config in filters:
            preset: Dict[str, Any] = {"name": f"{step.name}/{filter_config.name}", "step": step.name, "conditions": [], "left_out": []}
            presets.append(preset)
            if type(step).filter is not Step.filter:
                preset["left_out"].append("this step decides which rows to keep in its own way")
                continue
            for condition in step.filter_conditions(filter_config):
                name = step.column_name(condition.column)
                if name not in self.columns:
                    preset["left_out"].append(f"{name} has no values yet")
                    continue
                column, operator, value = self.columns[name], condition.operator, condition.value
                if operator in filtering.RELATIVE_OPERATORS and column.kind == NUMBER:
                    has_value = column.present if population.mask is None else column.present & population.mask
                    operator, value = filtering.resolve_relative(operator, value, column.values[has_value])
                if column.kind == NUMBER and operator in (filtering.AT_LEAST, filtering.AT_MOST) and value is not None:
                    preset["conditions"].append({"column": name, operator: _as_column_value(value, operator, column.values.dtype)})
                elif column.kind == FLAG and operator == "equals" and isinstance(value, bool):
                    preset["conditions"].append({"column": name, "equals": value})
                elif column.kind == LABEL and operator in ("equals", "in"):
                    wanted = [str(one) for one in (value if operator == "in" else [value])]
                    named = column.labels[: column.named_labels]
                    absent = [label for label in wanted if label not in named]
                    if absent:  # no row has the value, or it is one of the many that the page counts together
                        preset["left_out"].append(f"{name}: {', '.join(absent)} is not among the values the page names")
                    preset["conditions"].append({"column": name, "in": [label for label in wanted if label in named]})
                else:
                    preset["left_out"].append(f"{name} {condition.operator}: the page has no control for it")
        return presets

    def sections(self) -> List[Dict[str, str]]:
        """What the step's own ``report_sections`` wrote when ``launch.sh report`` last ran (tables and charts as HTML)."""
        path = os.path.join(self.work_folder.report_dir, SECTIONS_FILE)
        if not os.path.isfile(path):
            return []
        with open(path, encoding="utf-8") as handle:
            return json.load(handle).get(self.step.name, [])

    def describe(self, rows: Optional[str] = None) -> Dict[str, Any]:
        """What the page needs before any condition is set."""
        population = self.population(rows)
        presets = self.presets(population)
        thresholds: Dict[str, List[Any]] = {}
        for preset in presets:
            for condition in preset["conditions"]:
                for operator in (filtering.AT_LEAST, filtering.AT_MOST):
                    if operator in condition:
                        thresholds.setdefault(condition["column"], []).append(condition[operator])
        columns = []
        for column in self.columns.values():
            described: Dict[str, Any] = {
                "name": column.name, "step": column.step, "short": column.short, "description": column.description, "kind": column.kind,
            }
            if column.kind == NUMBER:
                also = thresholds.get(column.name, ())
                grid = np.unique(np.concatenate((column.grid, np.asarray(also, dtype=column.grid.dtype)))) if len(also) else column.grid
                described["grid"] = plain_list(grid)
                described["whole_numbers"] = column.values.dtype.kind in "iu"
            elif column.kind == LABEL:
                described["labels"], described["named_labels"] = column.labels, column.named_labels
            columns.append(described)
        return {
            "pipeline": self.pipeline.name,
            "step": self.step.name,
            "also": [step.name for step in self.shown[1:]],
            "steps": [{"name": step.name, "has_values": self.store.has_values(step.name)} for step in self.pipeline.steps],
            "rows": population.name,
            "row_lists": self.row_lists(),
            "rows_in": int(population.rows_per_corpus.sum()),
            "corpora": [{"name": name, "rows": int(rows_of)} for name, rows_of in zip(self.corpora, population.rows_per_corpus)],
            "columns": columns,
            "left_out_columns": self.left_out_columns,
            "presets": presets,
            "sections": self.sections(),
            "text": self.text.available,
        }

    # -- conditions ------------------------------------------------------------------------------

    def _column(self, name: Optional[str]) -> ColumnData:
        if name not in self.columns:
            raise EngineError(f"The page has no column '{name}'.")
        return self.columns[name]

    def _conditions(self, conditions: Sequence[Dict[str, Any]]) -> Dict[str, List[Tuple[str, Any]]]:
        """The conditions of a request by column, checked: ``{column, at_least | at_most | equals | in}`` each."""
        by_column: Dict[str, List[Tuple[str, Any]]] = {}
        for condition in conditions:
            name = condition.get("column")
            column = self._column(name)
            allowed = {NUMBER: (filtering.AT_LEAST, filtering.AT_MOST), FLAG: ("equals",), LABEL: ("in",)}[column.kind]
            operators = [key for key in condition if key != "column"]
            if not operators or any(key not in allowed for key in operators):
                raise EngineError(f"Column '{name}' is a {column.kind}: its conditions are {', '.join(allowed)}; got {sorted(operators)}.")
            for operator in operators:
                value = condition[operator]
                if column.kind == NUMBER and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    raise EngineError(f"Column '{name}' {operator}: expected a number, got {value!r}.")
                if column.kind == FLAG and not isinstance(value, bool):
                    raise EngineError(f"Column '{name}' equals: expected true or false, got {value!r}.")
                if column.kind == LABEL:
                    unknown = [label for label in value if label not in column.labels[: column.named_labels]] if isinstance(value, list) else [value]
                    if unknown:
                        raise EngineError(f"Column '{name}' in: {unknown!r} is not among its values.")
                by_column.setdefault(name, []).append((operator, value))
        return by_column

    def _fails(self, column: ColumnData, conditions: Sequence[Tuple[str, Any]]) -> np.ndarray:
        """For every row: whether it fails the column's conditions. A row without a value fails."""
        passes = column.present.copy()
        for operator, value in conditions:
            if column.kind == LABEL:  # held as positions in the list of labels
                passes &= np.isin(column.values, [column.labels.index(label) for label in value])
            else:
                passes &= filtering.passes_condition(operator, value, column.values, column.name)
        return ~passes

    def _fails_of(self, name: str, conditions: Sequence[Tuple[str, Any]]) -> np.ndarray:
        """``_fails`` of a column, taken from a state that is kept when it has the same conditions on the column:
        a change of one control then goes through the rows of one column, not of every column with a condition."""
        with self._lock:
            for state in self._evaluations.values():
                if state.conditions.get(name) == conditions:
                    return state.fails[name]
        return self._fails(self.columns[name], conditions)

    def _selected(self, datasets: Optional[Sequence[str]]) -> np.ndarray:
        if datasets is None:
            return np.ones(len(self.corpora), dtype=bool)
        unknown = [name for name in datasets if name not in self.corpora]
        if unknown:
            raise EngineError(f"The pipeline has no dataset {unknown!r}.")
        return np.isin(np.arange(len(self.corpora)), [self.corpora.index(name) for name in datasets])

    def evaluation(self, rows: Optional[str], datasets: Optional[Sequence[str]], conditions: Sequence[Dict[str, Any]]) -> Evaluation:
        """Apply the conditions to the rows of a row list in the selected datasets."""
        key = json.dumps([rows, None if datasets is None else sorted(datasets), list(conditions)], sort_keys=True)
        with self._lock:
            found = self._evaluations.get(key)
            if found is not None:
                self._evaluations.move_to_end(key)
                return found
        population = self.population(rows)
        selected = self._selected(datasets)
        base = population.mask
        if not selected.all():
            in_selected = selected[self.codes]
            base = in_selected if base is None else base & in_selected
        by_column = self._conditions(conditions)
        fails = {name: self._fails_of(name, its) for name, its in by_column.items()}
        if fails:
            failures = np.zeros(self.size, dtype=np.uint8)
            for fail in fails.values():
                failures += fail
            cut = failures > 0
            if base is not None:
                cut &= base
            cut_index = np.flatnonzero(cut)
            cut_failures = failures[cut_index]
        else:
            cut_index, cut_failures = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint8)
        found = Evaluation(population, selected, base, int(population.rows_per_corpus[selected].sum()), by_column, fails, cut_index, cut_failures)
        with self._lock:
            self._evaluations[key] = found
            while len(self._evaluations) > EVALUATIONS_KEPT:
                self._evaluations.popitem(last=False)
        return found

    # -- what the page shows ---------------------------------------------------------------------

    def evaluate(self, rows: Optional[str] = None, datasets: Optional[Sequence[str]] = None, conditions: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
        """Rows kept and cut, per dataset and per column. Every number is counted on all rows."""
        state = self.evaluation(rows, datasets, conditions)
        population, selected, cut_index = state.population, state.selected, state.cut_index
        cut_per_corpus = np.bincount(self.codes[cut_index], minlength=len(self.corpora))
        without_value = np.zeros(cut_index.size, dtype=bool)
        for name in state.fails:
            without_value |= ~self.columns[name].present[cut_index]

        def of_column(column: ColumnData) -> Dict[str, Any]:
            every = population.slots_per_corpus[column.name][selected].sum(axis=0)

            def without(rows_out: np.ndarray) -> np.ndarray:
                return every - np.bincount(column.slot_of_row[rows_out].astype(np.int64) + 1, minlength=column.slots + 1)[1:]

            kept_by_others = without(cut_index[state.cut_by_others(column.name)])
            answer: Dict[str, Any] = {
                "bars": chart_bars(column, every, kept_by_others, without(cut_index)),
                "with_value": int(population.with_value_per_corpus[column.name][selected].sum()),
            }
            if column.name in state.fails:
                fails_this = state.fails[column.name][cut_index]
                answer["alone"] = state.rows - int(fails_this.sum())
                answer["cut_after_others"] = int(state.only_cut_by(column.name).sum())
                if column.kind == NUMBER:
                    values, usable = column.values[cut_index], column.usable[cut_index]
                    low = [value for operator, value in state.conditions[column.name] if operator == filtering.AT_LEAST]
                    high = [value for operator, value in state.conditions[column.name] if operator == filtering.AT_MOST]
                    answer["cut_bottom"] = int((usable & (values < max(low))).sum()) if low else 0
                    answer["cut_top"] = int((usable & (values > min(high))).sum()) if high else 0
            return answer

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            per_column = dict(zip(self.columns, pool.map(of_column, self.columns.values())))
        return {
            "rows": state.rows,
            "kept": state.rows - int(cut_index.size),
            "cut": int(cut_index.size),
            "without_value": int(without_value.sum()),
            "datasets": [
                {"name": name, "rows": int(rows_of), "selected": bool(chosen), "kept": int(rows_of - cut) if chosen else 0}
                for name, rows_of, chosen, cut in zip(self.corpora, population.rows_per_corpus, selected, cut_per_corpus)
            ],
            "columns": per_column,
            "yaml": keep_lines(state.conditions, bool(without_value.any())),
        }

    def kept_keys(self, rows: Optional[str] = None, datasets: Optional[Sequence[str]] = None, conditions: Sequence[Dict[str, Any]] = ()) -> np.ndarray:
        """The row keys the conditions keep (for comparing with the pipeline's filter)."""
        state = self.evaluation(rows, datasets, conditions)
        return self.keys[self._without(state, state.cut_index)]

    def _without(self, state: Evaluation, cut: np.ndarray) -> np.ndarray:
        """For every row: whether it is among the page's rows and not at one of the positions ``cut``."""
        keep = np.ones(self.size, dtype=bool) if state.base is None else state.base.copy()
        keep[cut] = False
        return keep

    def _others_keep(self, state: Evaluation, column: str) -> np.ndarray:
        """For every row: whether it is among the page's rows and no condition on another column cuts it."""
        return self._without(state, state.cut_index[state.cut_by_others(column)])

    def _row(self, position: int, state: Evaluation) -> Dict[str, Any]:
        values: Dict[str, Any] = {}
        for column in self.columns.values():
            if not column.present[position]:
                values[column.name] = None
            elif column.kind == LABEL:
                values[column.name] = column.labels[int(column.values[position])]
            else:
                values[column.name] = plain(column.values[position])
        failed = [name for name, fail in state.fails.items() if fail[position]]
        return {"corpus": self.corpora[int(self.codes[position])], "file_id": int(self.file_id[position]), "line": int(self.line[position]),
                "values": values, "cut_by": failed}

    def _with_text(self, positions: Sequence[int], state: Evaluation) -> List[Dict[str, Any]]:
        listed = [self._row(int(position), state) for position in positions]
        if self.text.available:
            for row, (source, target) in zip(listed, self.text.text_of([int(position) for position in positions])):
                row["source"], row["target"] = source, target
        return listed

    def rows(
        self, rows: Optional[str] = None, datasets: Optional[Sequence[str]] = None, conditions: Sequence[Dict[str, Any]] = (),
        which: str = "cut", sort: Optional[str] = None, descending: bool = False, only: Optional[str] = None,
        offset: int = 0, limit: int = ROWS_LISTED,
    ) -> Dict[str, Any]:
        """One page of the rows of a kind, sorted by a column; rows without a value in it come last, ties keep the rows' order.
        Without a column the rows are in their order, or from the last with ``descending``.

        ``which``: ``cut``, ``kept``, or ``only`` (the rows that only the column ``only`` cuts).
        ``offset``: how many rows of that order come before the page; ``limit``: its rows (at most ``ROWS_LISTED``).
        """
        state = self.evaluation(rows, datasets, conditions)
        if which == "cut":
            positions = state.cut_index
        elif which == "only":
            positions = state.cut_index[state.only_cut_by(self._column(only).name)]
        elif which == "kept":
            positions = np.flatnonzero(self._without(state, state.cut_index))
        else:
            raise EngineError(f"which: expected cut, kept or only, got {which!r}.")
        offset, limit = max(0, int(offset)), max(0, min(int(limit), ROWS_LISTED))
        if sort is None:
            chosen = (positions[::-1] if descending else positions)[offset:offset + limit]
        else:
            column = self._column(sort)
            needed = offset + limit
            if needed <= SORTED_IN_PART_UP_TO:
                chosen = positions[first_sorted(self._ranks(column, positions), needed, descending)[offset:]]
            elif offset >= positions.size:
                chosen = positions[:0]
            else:  # a page far into the rows: sort them all once, and keep the order for the next pages
                key = (which, only, sort, bool(descending))
                order = state.orders.get(key)
                if order is None:
                    order = first_sorted(self._ranks(column, positions), positions.size, descending)
                    with self._lock:
                        state.orders.clear()  # one order per state: a second one would only take memory
                        state.orders[key] = order
                chosen = positions[order[offset:needed]]
        return {"matching": int(positions.size), "offset": offset, "rows": self._with_text(chosen, state)}

    @staticmethod
    def _ranks(column: ColumnData, positions: np.ndarray) -> np.ndarray:
        ranks = column.values[positions].astype(np.float64)
        ranks[~column.usable[positions]] = np.nan
        return ranks

    def bar(
        self, column: str, slots: Sequence[int], rows: Optional[str] = None, datasets: Optional[Sequence[str]] = None,
        conditions: Sequence[Dict[str, Any]] = (), limit: int = EXAMPLES_OF_A_BAR,
    ) -> Dict[str, Any]:
        """A few rows of one bar of a column's chart (its ``slots``, first and last): in the bar and kept by the conditions
        on other columns. The same ones every time."""
        data = self._column(column)
        if len(slots) != 2 or not 0 <= slots[0] <= slots[1] < data.slots:
            raise EngineError(f"Column '{column}' has no bar of the slots {list(slots)}.")
        state = self.evaluation(rows, datasets, conditions)
        in_bar = (data.slot_of_row >= slots[0]) & (data.slot_of_row <= slots[1])
        positions = np.flatnonzero(in_bar & self._others_keep(state, column))
        chosen = np.sort(np.random.default_rng(SEED).choice(positions, size=min(limit, positions.size), replace=False))
        return {"rows_in_bar": int(positions.size), "rows": self._with_text(chosen, state)}

    def quantiles(self, column: str, rows: Optional[str] = None, datasets: Optional[Sequence[str]] = None, conditions: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
        """The quantiles and the mean of a number among the rows that the conditions on other columns keep."""
        if column not in self.columns or self.columns[column].kind != NUMBER:
            raise EngineError(f"The page has no number column '{column}'.")
        data = self.columns[column]
        state = self.evaluation(rows, datasets, conditions)
        numbers = data.values[self._others_keep(state, column) & data.usable]
        if numbers.size == 0:
            return {"rows": 0, "headings": [], "values": []}
        headings, values = quantile_table(number_statistics(numbers))
        return {"rows": int(numbers.size), "headings": headings, "values": [plain(value) for value in values]}


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------


def _as_column_value(value: Any, operator: str, dtype: np.dtype) -> Any:
    """A threshold as a value of the column's type. For whole numbers, 20.5 as "at least" is 21 and as "at most" 20."""
    if dtype.kind in "iu":
        return int(math.ceil(value) if operator == filtering.AT_LEAST else math.floor(value))
    return plain_list(np.asarray([value], dtype=dtype))[0]


def first_sorted(ranks: np.ndarray, limit: int, descending: bool) -> np.ndarray:
    """The positions of the ``limit`` first values in sorted order. NaN comes last; equal values keep their order."""
    valid = np.flatnonzero(~np.isnan(ranks))
    numbers = -ranks[valid] if descending else ranks[valid]
    if numbers.size > limit > 0:
        threshold = np.partition(numbers, limit - 1)[limit - 1]
        before = np.flatnonzero(numbers < threshold)
        candidates = np.sort(np.concatenate((before, np.flatnonzero(numbers == threshold)[: limit - before.size])))
    else:
        candidates = np.arange(numbers.size)
    chosen = valid[candidates[np.argsort(numbers[candidates], kind="stable")]][:limit]
    if chosen.size < limit:
        chosen = np.concatenate((chosen, np.flatnonzero(np.isnan(ranks))[: limit - chosen.size]))
    return chosen


def _yaml_number(value: Any) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def keep_lines(conditions: Dict[str, List[Tuple[str, Any]]], rows_without_value: bool) -> str:
    """Conditions as the ``keep:`` lines of one filter in the pipeline yaml.

    Columns are written ``<step>.<column>``, so the lines can go under any step, whichever steps
    the page shows. ``missing: drop`` is added when a row of the page has no value in a column
    that has a condition.
    """
    lines = []
    for name, its in conditions.items():
        for operator, value in its:
            if operator == "in":
                written = "[" + ", ".join(json.dumps(label, ensure_ascii=False) for label in value) + "]"
            elif operator == "equals":
                written = "true" if value else "false"
            else:
                written = _yaml_number(value)
            lines.append(f"  - {{column: {name}, {operator}: {written}}}")
    if not lines:
        return "keep: []"
    return "keep:\n" + "\n".join(lines) + ("\nmissing: drop" if rows_without_value else "")
