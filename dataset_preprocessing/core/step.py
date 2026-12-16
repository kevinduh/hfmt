"""The step interface (features/17_dataset_preprocessing, plan "The step interface").

A step is a directory ``steps/<type>/`` whose ``step.py`` defines one subclass of ``Step``. Every step
works in two passes, plus a report:

    compute(rows)                  pass 1: the text of some rows of one shard -> the step's columns for
                                   those rows. May be slow; done once per row.
    filter(table, filter_config)   pass 2: columns for a row list -> which rows are kept. Seconds to
                                   minutes; repeatable.
    report_sections(context)       what the step adds to the pipeline's report page.

The base class supplies the default filter (conditions on columns), and the report page shows every
declared column without step-specific code, so most steps only write ``compute``. A step never changes text.

Besides the class, ``step.py`` holds three module-level constants that the config check reads without
importing the module (see ``core/config.py``): ``STEP_SETTINGS``, ``FILTER_SETTINGS`` and
``FINGERPRINT_SETTINGS``. Libraries that only the step's own environment has (torch, COMET, ...) are
imported inside ``compute``, because filters and reports of every step run in the CPU environment.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Mapping, Sequence

import numpy as np

from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR, Condition, FilterConfig, PipelineConfig, StepConfig

if TYPE_CHECKING:  # these modules import this one
    from dataset_preprocessing.core.filtering import FilterOutcome
    from dataset_preprocessing.core.report import ReportContext, ReportSection
    from dataset_preprocessing.core.store import Table

NUMBER = "number"  # shown as a histogram with quantiles and a threshold table
FLAG = "flag"  # true or false; shown as counts
LABEL = "label"  # text; shown as counts per value


class StepError(Exception):
    """A step directory that cannot be loaded, or a step that returned something it did not declare."""


@dataclass(frozen=True)
class Column:
    """One column a step computes.

    ``dtype``: a numpy type name (``float32``, ``int32``, ``uint64``, ``bool``) or ``str``.
    ``report``: False keeps the column out of reports (a hash has no distribution worth showing).
    """

    dtype: str
    description: str = ""
    report: bool = True

    @property
    def kind(self) -> str:
        """``NUMBER``, ``FLAG`` or ``LABEL``."""
        if self.dtype == "str":
            return LABEL
        return FLAG if self.dtype == "bool" else NUMBER


@dataclass
class ShardRows:
    """The rows of one shard that pass 1 is asked to compute: their keys and both sides of their text."""

    shard: int
    keys: np.ndarray
    source: List[str]
    target: List[str]

    def __len__(self) -> int:
        return int(self.keys.size)


class Step:
    """Base class of every step type. A subclass sets ``columns`` and writes ``compute``."""

    columns: Dict[str, Column] = {}

    def __init__(self, step_config: StepConfig, pipeline: PipelineConfig) -> None:
        self.config = step_config
        self.pipeline = pipeline
        self.name = step_config.name
        self.settings: Mapping[str, object] = step_config.settings

    # -- pass 1 --------------------------------------------------------------------------------

    def check_compute(self) -> None:
        """Fail (``StepError``) on settings the step cannot compute with, before its jobs are submitted. The default: no check."""

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        """The step's columns for the given rows: one value per row, in the rows' order."""
        raise NotImplementedError(f"Step type '{self.config.type}' has no compute().")

    def checked_columns(self, rows: ShardRows, computed: Mapping[str, Sequence]) -> Dict[str, np.ndarray]:
        """What ``compute`` returned, as arrays of the declared types. Fails if it does not match ``columns``."""
        if set(computed) != set(self.columns):
            raise StepError(
                f"Step '{self.name}': compute() returned the columns {sorted(computed)}, "
                f"but the step declares {sorted(self.columns)}."
            )
        checked = {}
        for name, column in self.columns.items():
            values = computed[name]
            if len(values) != len(rows):
                raise StepError(f"Step '{self.name}': column '{name}' has {len(values)} values for {len(rows)} rows.")
            if column.dtype == "str":
                checked[name] = np.array([None if value is None else str(value) for value in values], dtype=object)
            else:
                checked[name] = np.asarray(values).astype(column.dtype)
        return checked

    # -- pass 2 --------------------------------------------------------------------------------

    def column_name(self, column: str) -> str:
        """The full name of a column in a table: ``<step>.<column>``; a name with a dot is another step's."""
        return column if "." in column else f"{self.name}.{column}"

    def filter_conditions(self, filter_config: FilterConfig) -> Sequence[Condition]:
        """The conditions of a filter of this step. The default: those under its ``keep:``.

        A step whose filters have settings of their own (``FILTER_SETTINGS``) adds here the conditions
        those settings stand for. The default filter then applies them with the others, ``filter.yaml``
        records what each one passes, and the step's report page shows them as set controls.
        """
        return filter_config.conditions

    def filter_columns(self, filter_config: FilterConfig) -> List[str]:
        """The columns (full names) a filter of this step reads. The default: those its conditions name."""
        return list(dict.fromkeys(self.column_name(condition.column) for condition in self.filter_conditions(filter_config)))

    def filter(self, table: "Table", filter_config: FilterConfig) -> "FilterOutcome":
        """Which rows of the table are kept. The default applies the filter's conditions to columns."""
        from dataset_preprocessing.core import filtering

        return filtering.apply_conditions(table, self, filter_config)

    # -- report --------------------------------------------------------------------------------

    def report_columns(self) -> List[str]:
        """The columns (full names) the report page shows: every column not marked ``report=False``."""
        return [self.column_name(name) for name, column in self.columns.items() if column.report]

    def column_kind(self, full_name: str, values: np.ndarray) -> str:
        """``NUMBER``, ``FLAG`` or ``LABEL`` for a column of a table; another step's column goes by its values."""
        step_name, _, column = full_name.partition(".")
        if step_name == self.name and column in self.columns:
            return self.columns[column].kind
        if values.dtype == object:
            return LABEL
        return FLAG if values.dtype == bool else NUMBER

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """Step-specific additions to the report page, shown below its own parts. The default: none."""
        return []


def load_step(step_config: StepConfig, pipeline: PipelineConfig, steps_dir: str = DEFAULT_STEPS_DIR) -> Step:
    """Import ``steps/<type>/step.py`` and return an instance of the one ``Step`` subclass it defines."""
    step_file = os.path.join(steps_dir, step_config.type, "step.py")
    if not os.path.isfile(step_file):
        raise StepError(f"Step type '{step_config.type}': there is no {step_file}.")
    module_name = f"dataset_preprocessing_step_{step_config.type}"
    specification = importlib.util.spec_from_file_location(module_name, step_file)
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module  # a dataclass in the step file looks its module up there
    specification.loader.exec_module(module)
    classes = [
        value
        for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Step) and value is not Step and value.__module__ == module_name
    ]
    if len(classes) != 1:
        raise StepError(f"{step_file} must define exactly one subclass of Step; it defines {len(classes)}.")
    return classes[0](step_config, pipeline)
