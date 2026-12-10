"""Row ids and row lists (features/17_dataset_preprocessing, plan "Terms").

A row is one sentence pair. Its id is ``(file_id, line)``: the number of its raw corpus file in the
pipeline yaml and its line number in that file, counted from 1 (so ``sed -n '<line>p'`` on the raw
file shows it). The id is the same on every machine and in the sample and the full pipeline.

A row list is a set of row ids, stored as a Parquet file with the columns ``file_id`` and ``line``.
Every filter and every subset is a row list; ``all`` is every ingested row. Steps take row lists as
input and filters give them as output.

In memory a row id is one 64-bit integer, the **row key** ``file_id * 2**32 + line``, so that sets of
rows are sorted integer arrays and set operations are numpy calls.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_preprocessing.core.atomic import atomic_write_parquet
from dataset_preprocessing.core.config import ALL_ROWS, SUBSET_PREFIX

_LINE_BITS = 32
_LINE_MASK = (1 << _LINE_BITS) - 1
_LARGEST = 2**31 - 1  # file ids and line numbers are stored as 32-bit integers in the Parquet files


class RowListError(Exception):
    """A row list that cannot be read, or a name that resolves to none."""


def row_keys(file_id: Union[int, np.ndarray], line: Union[int, np.ndarray]) -> np.ndarray:
    """The 64-bit keys of rows given as file ids and line numbers (lines count from 1)."""
    file_id = np.asarray(file_id, dtype=np.int64)
    line = np.asarray(line, dtype=np.int64)
    if file_id.size and (file_id.min() < 0 or file_id.max() > _LARGEST):
        raise RowListError("A file id must be between 0 and 2^31 - 1.")
    if line.size and (line.min() < 1 or line.max() > _LARGEST):
        raise RowListError("A line number must be between 1 and 2^31 - 1 (lines count from 1).")
    return (file_id << _LINE_BITS) | line


def split_row_keys(keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The file ids and line numbers of row keys, as two int32 arrays."""
    keys = np.asarray(keys, dtype=np.int64)
    return (keys >> _LINE_BITS).astype(np.int32), (keys & _LINE_MASK).astype(np.int32)


def row_table(keys: np.ndarray) -> pa.Table:
    """The ``file_id`` and ``line`` columns of a Parquet file, for the given row keys in their order."""
    file_id, line = split_row_keys(keys)
    return pa.table({"file_id": pa.array(file_id, type=pa.int32()), "line": pa.array(line, type=pa.int32())})


def keys_of_table(table: pa.Table) -> np.ndarray:
    """The row keys of a table that carries ``file_id`` and ``line`` columns, in the table's order."""
    for column in ("file_id", "line"):
        if column not in table.column_names:
            raise RowListError(f"The table has no '{column}' column.")
    return row_keys(table.column("file_id").to_numpy(), table.column("line").to_numpy())


def sorted_unique(keys: np.ndarray) -> np.ndarray:
    """The keys sorted and without repeats. Keys that are already so are returned as they are.

    Row lists are written sorted, so the check (one pass) nearly always saves the sort, which on
    27 million keys takes seconds.
    """
    keys = np.asarray(keys, dtype=np.int64)
    if keys.size < 2 or bool(np.all(keys[1:] > keys[:-1])):
        return keys
    return np.unique(keys)


def write_row_list(path: str, keys: Iterable[int]) -> int:
    """Write a row list to ``path`` (sorted, without repeats, atomically). Returns the number of rows."""
    unique_keys = sorted_unique(np.asarray(list(keys) if not isinstance(keys, np.ndarray) else keys, dtype=np.int64))
    atomic_write_parquet(path, row_table(unique_keys))
    return int(unique_keys.size)


def read_row_list(path: str) -> np.ndarray:
    """Read a row list file as a sorted array of row keys."""
    if not os.path.isfile(path):
        raise RowListError(f"There is no row list at {path}.")
    keys = keys_of_table(pq.read_table(path, columns=["file_id", "line"]))
    return sorted_unique(keys)


def contains(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """For each of ``keys``: whether it is in ``sorted_keys``, a sorted row list without repeats.

    A binary search per key. ``np.isin`` sorts both arrays together, which for one shard against a
    row list of 24 million rows took 12 seconds where this takes 10 milliseconds.
    """
    keys = np.asarray(keys, dtype=np.int64)
    if sorted_keys.size == 0:
        return np.zeros(keys.shape, dtype=bool)
    positions = np.searchsorted(sorted_keys, keys)
    positions[positions == sorted_keys.size] = 0  # beyond the last key: compare with any key, it differs
    return sorted_keys[positions] == keys


def intersect(row_lists: Sequence[np.ndarray]) -> np.ndarray:
    """The rows that are in every one of the given row lists (sorted row keys)."""
    if not row_lists:
        raise RowListError("Cannot intersect an empty list of row lists.")
    result = sorted_unique(row_lists[0])
    for other in row_lists[1:]:
        result = result[contains(sorted_unique(other), result)]
    return result


def row_list_path(name: str, work_folder) -> Optional[str]:
    """The file behind a row-list name, or None for ``all`` (which has no file of its own).

    ``<step>/<filter name>`` is the output of a filter; ``subsets/<name>`` is a subset.
    ``work_folder`` is a ``store.WorkFolder``.
    """
    if name == ALL_ROWS:
        return None
    if name.startswith(SUBSET_PREFIX):
        return work_folder.subset_row_list(name[len(SUBSET_PREFIX):])
    step_name, separator, filter_name = name.partition("/")
    if not separator or not step_name or not filter_name or "/" in filter_name:
        raise RowListError(f"'{name}' is not a row-list name: use 'all', '<step>/<filter name>' or 'subsets/<name>'.")
    return work_folder.filter_row_list(step_name, filter_name)


def resolve_row_list(names: Union[str, Sequence[str]], work_folder) -> np.ndarray:
    """The rows named by one row-list name or by several (then: the rows that are in every one).

    Returns sorted row keys. Fails with the name when a filter has not been run or a subset has not
    been built yet.
    """
    names = [names] if isinstance(names, str) else list(names)
    if not names:
        raise RowListError("No row list was named.")
    row_lists = []
    for name in dict.fromkeys(names):  # each name once, in the order given
        path = row_list_path(name, work_folder)
        if path is None:
            row_lists.append(work_folder.all_row_keys())
        elif not os.path.isfile(path):
            kind = "subset has not been built" if name.startswith(SUBSET_PREFIX) else "filter has not been run"
            raise RowListError(f"Row list '{name}': the {kind} (no {path}).")
        else:
            row_lists.append(read_row_list(path))
    return intersect(row_lists)
