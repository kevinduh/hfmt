"""Pass 2: filters (features/17_dataset_preprocessing, plan "The step interface").

A filter reads columns for a row list and writes the list of rows it keeps:

    steps/<step>/filters/<filter name>/kept.parquet    the row list (file_id, line)
    steps/<step>/filters/<filter name>/filter.yaml     input, parameters, resolved thresholds, counts,
                                                       the fingerprints of the steps whose columns it read,
                                                       the counts a step's own filter adds (details)

What a filter does to the data is looked at in the report page of its step, which opens with the
conditions of the step's configured filters already set (``core/report_server.py``).

The default filter applies conditions to columns; all of them must hold for a row to be kept:

    fixed      equals, in, at_least, at_most
    relative   drop_top_fraction, drop_bottom_fraction, keep_top_rows, keep_bottom_rows

A relative condition is resolved against the filter's input rows to a fixed threshold, which is
written to ``filter.yaml``; the same input therefore always gives the same rows. Rows that tie with
the threshold are kept, so a relative condition never has to choose between equal rows: it may keep
slightly more rows than asked for, never fewer.

A row without a value in a column a condition names stops the filter (the step has not been run on
it), unless the filter says ``missing: drop``. A value that is not a number (NaN) fails every
numeric condition.
"""

from __future__ import annotations

import datetime
import hashlib
import math
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write_text
from dataset_preprocessing.core.config import (
    DEFAULT_STEPS_DIR,
    Condition,
    ConfigError,
    FilterConfig,
    PipelineConfig,
    load_pipeline,
    save_resolved,
)
from dataset_preprocessing.core.store import StoreError, Table, WorkFolder, load_table

if TYPE_CHECKING:
    from dataset_preprocessing.core.step import Step

RELATIVE_OPERATORS = ("drop_top_fraction", "drop_bottom_fraction", "keep_top_rows", "keep_bottom_rows")
AT_LEAST, AT_MOST = "at_least", "at_most"


class FilterError(Exception):
    """A filter that cannot be applied: a column without values, or a condition that does not fit its column."""


@dataclass(frozen=True)
class ResolvedCondition:
    """A condition as it was applied: relative ones carry the fixed threshold they resolved to."""

    column: str  # the full name, <step>.<column>
    operator: str
    value: Any
    resolved_operator: str  # for a relative condition: at_least or at_most; otherwise the operator itself
    resolved_value: Any
    rows_passing: int

    def as_plain(self) -> Dict[str, Any]:
        plain = {"column": self.column, "operator": self.operator, "value": self.value, "rows_passing": self.rows_passing}
        if self.operator in RELATIVE_OPERATORS:
            plain["resolved"] = {"operator": self.resolved_operator, "value": self.resolved_value}
        return plain


@dataclass
class FilterOutcome:
    """What a filter decided for a table: a mask of the kept rows, and how it got there."""

    kept: np.ndarray
    resolved: List[ResolvedCondition]
    rows_without_value: int = 0
    details: Optional[Dict[str, Any]] = None  # counts a step's own filter adds to filter.yaml (numbers only)

    @property
    def rows_kept(self) -> int:
        return int(self.kept.sum())


@dataclass(frozen=True)
class FilterSummary:
    """What running a filter wrote. Counts only."""

    step: str
    filter: str
    rows_in: int
    rows_without_value: int
    rows_kept: int
    row_list_path: str
    details: Optional[Dict[str, Any]] = None


# ----------------------------------------------------------------------------------------------
# Thresholds of relative conditions (also used by the report's threshold tables)
# ----------------------------------------------------------------------------------------------


def bottom_threshold(sorted_values: np.ndarray, rows_to_drop: int) -> float:
    """The smallest value that is kept when the ``rows_to_drop`` lowest rows are dropped.

    Rows are kept when their value is at least this. Rows that tie with it are kept too.
    """
    rows_to_drop = min(max(rows_to_drop, 0), sorted_values.size - 1)
    return sorted_values[rows_to_drop].item()


def top_threshold(sorted_values: np.ndarray, rows_to_drop: int) -> float:
    """The largest value that is kept when the ``rows_to_drop`` highest rows are dropped.

    Rows are kept when their value is at most this. Rows that tie with it are kept too.
    """
    rows_to_drop = min(max(rows_to_drop, 0), sorted_values.size - 1)
    return sorted_values[sorted_values.size - 1 - rows_to_drop].item()


def rows_in_fraction(fraction: float, rows: int) -> int:
    """How many rows a fraction of ``rows`` is, rounded down (0.29 of 100 rows is 29, not 28)."""
    return math.floor(fraction * rows + 1e-9)


def resolve_relative(operator: str, value: Any, values: np.ndarray) -> Tuple[str, Optional[float]]:
    """Turn a relative condition into ``(at_least | at_most, threshold)`` for the given column values.

    ``values`` are the column's values over the filter's input rows. NaN is left out of the ranking.
    Returns a threshold of None when there is no value to rank (then no row passes).
    """
    ranked = np.sort(values[~np.isnan(values)] if values.dtype.kind == "f" else values)
    if ranked.size == 0:
        return (AT_LEAST if operator in ("drop_bottom_fraction", "keep_top_rows") else AT_MOST), None
    if operator == "drop_bottom_fraction":
        return AT_LEAST, bottom_threshold(ranked, rows_in_fraction(value, ranked.size))
    if operator == "drop_top_fraction":
        return AT_MOST, top_threshold(ranked, rows_in_fraction(value, ranked.size))
    if operator == "keep_top_rows":
        return AT_LEAST, bottom_threshold(ranked, ranked.size - value)
    if operator == "keep_bottom_rows":
        return AT_MOST, top_threshold(ranked, ranked.size - value)
    raise FilterError(f"'{operator}' is not a relative condition.")


def passes_condition(operator: str, value: Any, values: np.ndarray, column: str) -> np.ndarray:
    """Which values satisfy a fixed condition. The report server applies conditions with this function too."""
    is_number = values.dtype.kind in "iuf"
    if operator == "equals":
        return values == value
    if operator == "in":
        return np.isin(values, np.asarray(value, dtype=object) if values.dtype == object else value)
    if not is_number:
        raise FilterError(f"Column '{column}' is not numeric, so '{operator}' cannot be applied to it.")
    if operator == AT_LEAST:
        return values >= value
    if operator == AT_MOST:
        return values <= value
    raise FilterError(f"Unknown operator '{operator}'.")


def apply_conditions(table: Table, step: "Step", filter_config: FilterConfig) -> FilterOutcome:
    """The default filter: keep the rows of the table for which every condition holds."""
    columns = [step.column_name(condition.column) for condition in filter_config.conditions]
    has_value = np.ones(len(table), dtype=bool)
    for column in dict.fromkeys(columns):
        if column not in table.columns:
            raise FilterError(f"The table has no column '{column}'.")
        absent = int((~table.present[column]).sum())
        if absent and filter_config.missing == "stop":
            raise FilterError(
                f"Filter '{step.name}/{filter_config.name}': {absent:,} of {len(table):,} input rows have no value in "
                f"'{column}'. Run that step on them first, or set 'missing: drop' in the filter to drop them."
            )
        has_value &= table.present[column]

    kept = has_value.copy()
    resolved = []
    for condition, column in zip(filter_config.conditions, columns):
        values = table.columns[column]
        operator, value = condition.operator, condition.value
        if operator in RELATIVE_OPERATORS:
            if values.dtype.kind not in "iuf":
                raise FilterError(f"Column '{column}' is not numeric, so '{operator}' cannot be applied to it.")
            operator, value = resolve_relative(condition.operator, condition.value, values[has_value])
        passes = np.zeros(len(table), dtype=bool) if value is None else passes_condition(operator, value, values, column)
        passes &= has_value
        kept &= passes
        resolved.append(ResolvedCondition(column, condition.operator, condition.value, operator, value, int(passes.sum())))
    return FilterOutcome(kept=kept, resolved=resolved, rows_without_value=int((~has_value).sum()))


# ----------------------------------------------------------------------------------------------
# Running a filter of a pipeline
# ----------------------------------------------------------------------------------------------


def row_list_digest(keys: np.ndarray) -> str:
    """A short hash of a row list, to tell later whether it is still the one a filter was made from."""
    return hashlib.sha256(rows_module.sorted_unique(keys).tobytes()).hexdigest()[:16]


def _plain_condition(condition: Condition) -> Dict[str, Any]:
    return {"column": condition.column, condition.operator: condition.value}


def filter_parameters(filter_config: FilterConfig) -> Dict[str, Any]:
    """A filter's parameters as ``filter.yaml`` records them. ``status`` compares them with the config."""
    return {
        "keep": [_plain_condition(condition) for condition in filter_config.conditions],
        "missing": filter_config.missing,
        **dict(filter_config.settings),
    }


def column_fingerprints(pipeline: PipelineConfig, columns: Sequence[str]) -> Dict[str, str]:
    """The fingerprint of every step whose columns a filter reads (columns are named ``<step>.<column>``).

    ``status`` compares them with the config: a filter is out of date once a step it read was
    recomputed with another checkpoint or precision.
    """
    steps = dict.fromkeys(column.partition(".")[0] for column in columns)
    return {name: pipeline.step(name).fingerprint for name in steps}


def run_filter(
    pipeline: PipelineConfig,
    step_name: str,
    filter_name: str,
    steps_dir: str = DEFAULT_STEPS_DIR,
) -> FilterSummary:
    """Run one configured filter: write its row list and its ``filter.yaml``."""
    from dataset_preprocessing.core.step import load_step

    step_config = pipeline.step(step_name)
    filter_config = pipeline.filter(step_name, filter_name)
    step = load_step(step_config, pipeline, steps_dir)
    work_folder = WorkFolder(pipeline.work_folder)

    inputs = []
    for name in filter_config.input:
        keys = rows_module.resolve_row_list(name, work_folder)
        inputs.append({"name": name, "rows": int(keys.size), "digest": row_list_digest(keys)})
    table = load_table(pipeline, step.filter_columns(filter_config), rows=list(filter_config.input))
    outcome = step.filter(table, filter_config)
    if outcome.kept.shape != (len(table),) or outcome.kept.dtype != bool:
        raise FilterError(f"Step '{step_name}': filter() must return one true/false value per row of the table.")

    kept_keys = table.keys[outcome.kept]
    row_list_path = work_folder.filter_row_list(step_name, filter_name)
    rows_module.write_row_list(row_list_path, kept_keys)
    record = {
        "step": step_name,
        "filter": filter_name,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "input": inputs,
        "parameters": filter_parameters(filter_config),
        "column_fingerprints": column_fingerprints(pipeline, step.filter_columns(filter_config)),
        "resolved": [condition.as_plain() for condition in outcome.resolved],
        "counts": {
            "input": len(table),
            "without_value": outcome.rows_without_value,
            "kept": outcome.rows_kept,
            "dropped": len(table) - outcome.rows_kept,
        },
        "kept_digest": row_list_digest(kept_keys),
    }
    if outcome.details:
        record["details"] = outcome.details
    atomic_write_text(work_folder.filter_yaml(step_name, filter_name), yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
    return FilterSummary(step_name, filter_name, len(table), outcome.rows_without_value, outcome.rows_kept, row_list_path, outcome.details)


def read_filter_record(work_folder: WorkFolder, step_name: str, filter_name: str) -> Optional[dict]:
    """The ``filter.yaml`` of a filter that has been run, or None."""
    path = work_folder.filter_yaml(step_name, filter_name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.filtering <pipeline yaml> <step> <filter name> [--sample]``."""
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    sample = True if "--sample" in arguments else None  # None: SAMPLE=1 in the environment decides
    arguments = [argument for argument in arguments if argument != "--sample"]
    if len(arguments) != 3:
        print("Usage: python -m dataset_preprocessing.core.filtering <pipeline yaml> <step> <filter name> [--sample]", file=sys.stderr)
        return 2
    from dataset_preprocessing.core.step import StepError

    try:
        pipeline = load_pipeline(arguments[0], sample=sample)
        summary = run_filter(pipeline, arguments[1], arguments[2])
    except (ConfigError, FilterError, StoreError, StepError, rows_module.RowListError) as error:
        print(f"filter: {error}", file=sys.stderr)
        return 1
    save_resolved(pipeline)
    print(f"Filter '{summary.step}/{summary.filter}' of pipeline '{pipeline.name}'")
    print(f"  input rows: {summary.rows_in:,}    without a value: {summary.rows_without_value:,}    kept: {summary.rows_kept:,}")
    for name, value in (summary.details or {}).items():
        print(f"  {name.replace('_', ' ')}: {value:,}")
    print(f"  row list: {summary.row_list_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
