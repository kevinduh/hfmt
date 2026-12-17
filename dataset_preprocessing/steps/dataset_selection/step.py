"""The dataset of every row, so that a filter can leave whole datasets out by file id
(features/17_dataset_preprocessing, todo W).

A row's dataset is the corpus of its raw file: an entry of ``files:`` in the pipeline yaml, whose
``file_id`` is the first half of the row's id. The step stores the corpus name as a column. A filter
of the step names the files to leave out (``exclude_file_ids``), which becomes an ordinary condition
on that column: ``filter.yaml`` records what it keeps and the step's report page shows it as ticked
values.

The step needs no model and reads no text; it runs in the shared CPU environment. See README.md for
what leaving a dataset out does to ``deduplicate``.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from dataset_preprocessing.core.config import Condition, FilterConfig
from dataset_preprocessing.core.rows import split_row_keys
from dataset_preprocessing.core.step import Column, ShardRows, Step, StepError

STEP_SETTINGS = {}
FILTER_SETTINGS = {"exclude_file_ids": []}  # file_id values of the pipeline's files: the datasets a filter leaves out
FINGERPRINT_SETTINGS = []

DATASET = "dataset"


class DatasetSelectionStep(Step):
    """Per row: the dataset (corpus) it comes from. Its filters leave out the datasets of the file ids they name."""

    columns = {DATASET: Column("str", "the dataset (corpus) the row comes from: the corpus of its raw file in the pipeline yaml")}

    def datasets_by_file_id(self) -> Dict[int, str]:
        """The corpus name of every file id of the pipeline's ``files``."""
        return {corpus_file.file_id: corpus_file.corpus for corpus_file in self.pipeline.files}

    # -- pass 1 ----------------------------------------------------------------------------------

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        datasets = self.datasets_by_file_id()
        file_ids, _ = split_row_keys(rows.keys)
        unknown = sorted(set(file_ids.tolist()) - set(datasets))
        if unknown:
            raise StepError(f"Step '{self.name}': shard {rows.shard} holds rows of the file ids {unknown}, which the pipeline's files do not list.")
        return {DATASET: [datasets[file_id] for file_id in file_ids.tolist()]}

    # -- pass 2 ----------------------------------------------------------------------------------

    def excluded_file_ids(self, filter_config: FilterConfig) -> List[int]:
        """The filter's ``exclude_file_ids``. Fails on a value that is not a file id of the pipeline's ``files``."""
        excluded = list(filter_config.settings["exclude_file_ids"])
        datasets = self.datasets_by_file_id()
        wrong = [file_id for file_id in excluded if isinstance(file_id, bool) or not isinstance(file_id, int) or file_id not in datasets]
        if wrong:
            raise StepError(
                f"Filter '{self.name}/{filter_config.name}': exclude_file_ids holds {wrong!r}, "
                f"not among the file ids of the pipeline's files ({', '.join(str(file_id) for file_id in sorted(datasets))})."
            )
        return excluded

    def filter_conditions(self, filter_config: FilterConfig) -> Sequence[Condition]:
        """The filter's conditions; when ``exclude_file_ids`` names files, also: the dataset is one of the others."""
        conditions = list(filter_config.conditions)
        excluded = set(self.excluded_file_ids(filter_config))
        if excluded:
            kept = [corpus_file.corpus for corpus_file in self.pipeline.files if corpus_file.file_id not in excluded]
            if not kept:
                raise StepError(f"Filter '{self.name}/{filter_config.name}': exclude_file_ids leaves out every dataset.")
            conditions.append(Condition(DATASET, "in", kept))
        return conditions
