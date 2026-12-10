"""Check that a step gave every sampled row the same values in the sample and in the full pipeline.

    python dataset_preprocessing/tools/compare_sample_with_full.py <pipeline yaml> <step> [<step> ...]

A sampled row keeps the row id (file_id, line) it has in the full data, so its values must be the
same in both work folders. A difference means a row id points at different text in the two (a raw
file that changed between the two ingests, a misaligned shard) or that the step is not
deterministic. Run it inside the CPU environment after the step has run on both. It prints counts
only, never text, and exits with an error when anything differs or a value is missing.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import rows as rows_module  # noqa: E402
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR, ConfigError, load_pipeline  # noqa: E402
from dataset_preprocessing.core.step import StepError, load_step  # noqa: E402
from dataset_preprocessing.core.store import StoreError, load_table  # noqa: E402


@dataclass(frozen=True)
class ColumnComparison:
    """One column over the sampled rows. Counts only."""

    column: str
    value_in_both: int
    differ: int
    largest_difference: Optional[float]  # numeric columns: the largest absolute difference


@dataclass(frozen=True)
class Comparison:
    """A step's values for the sampled rows, in the sample against the full pipeline."""

    step: str
    sample_rows: int
    found_in_full: int
    columns: List[ColumnComparison]

    @property
    def same(self) -> bool:
        """Every sampled row is in the full pipeline and has the same value there, in every column."""
        return self.found_in_full == self.sample_rows and all(
            column.value_in_both == self.sample_rows and column.differ == 0 for column in self.columns
        )


def compare(pipeline_yaml: str, step_name: str, steps_dir: str = DEFAULT_STEPS_DIR) -> Comparison:
    """Compare the columns of one step for the sample's rows in the two work folders."""
    sample = load_pipeline(pipeline_yaml, sample=True, steps_dir=steps_dir)
    full = load_pipeline(pipeline_yaml, sample=False, steps_dir=steps_dir)
    step = load_step(full.step(step_name), full, steps_dir)
    names = [step.column_name(name) for name in step.columns]

    in_sample = load_table(sample, names)
    in_full = load_table(full, names, rows=in_sample.keys)
    found = rows_module.contains(rows_module.sorted_unique(in_full.keys), in_sample.keys)
    sample_order = np.argsort(in_sample.keys[found], kind="stable")
    full_order = np.argsort(in_full.keys, kind="stable")  # the same rows, each in its own ingest order

    columns = []
    for name in names:
        sample_values = in_sample.columns[name][found][sample_order]
        full_values = in_full.columns[name][full_order]
        both = in_sample.present[name][found][sample_order] & in_full.present[name][full_order]
        if sample_values.dtype.kind == "f" or full_values.dtype.kind == "f":
            equal = (sample_values == full_values) | (np.isnan(sample_values) & np.isnan(full_values))
        else:
            equal = sample_values == full_values
        largest = None
        if sample_values.dtype.kind in "iuf" and both.any():
            gaps = np.abs(sample_values[both].astype(np.float64) - full_values[both].astype(np.float64))
            largest = float(np.nanmax(gaps)) if not np.all(np.isnan(gaps)) else 0.0
        columns.append(ColumnComparison(name.partition(".")[2], int(both.sum()), int((both & ~equal).sum()), largest))
    return Comparison(step_name, len(in_sample), int(found.sum()), columns)


def format_comparison(comparison: Comparison, sample_name: str, full_name: str) -> str:
    """The lines the tool prints for one step."""
    lines = [
        f"Step '{comparison.step}': pipeline '{sample_name}' against '{full_name}'",
        f"  sampled rows: {comparison.sample_rows:,}    found in the full pipeline: {comparison.found_in_full:,}",
        f"  {'column':<34}{'value in both':>15}{'differ':>10}{'largest difference':>21}",
    ]
    for column in comparison.columns:
        largest = "" if column.largest_difference is None else f"{column.largest_difference:g}"
        lines.append(f"  {column.column:<34}{column.value_in_both:>15,}{column.differ:>10,}{largest:>21}")
    lines.append(
        "  SAME: every sampled row has the same values in both pipelines."
        if comparison.same
        else "  DIFFERENT: see the counts above (a value missing in one pipeline counts as different)."
    )
    return "\n".join(lines)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    if len(arguments) < 2:
        print("Usage: python dataset_preprocessing/tools/compare_sample_with_full.py <pipeline yaml> <step> [<step> ...]", file=sys.stderr)
        return 2
    same = True
    try:
        sample_name = load_pipeline(arguments[0], sample=True).name
        full_name = load_pipeline(arguments[0], sample=False).name
        for step_name in arguments[1:]:
            comparison = compare(arguments[0], step_name)
            print(format_comparison(comparison, sample_name, full_name))
            same = same and comparison.same
    except (ConfigError, StoreError, StepError, rows_module.RowListError) as error:
        print(f"compare_sample_with_full: {error}", file=sys.stderr)
        return 1
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
