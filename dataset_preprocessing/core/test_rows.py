"""Tests for core/rows.py (features/17_dataset_preprocessing, todo B2). Made-up row ids only.

Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_rows.py
"""

import os
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import rows  # noqa: E402
from dataset_preprocessing.core.rows import RowListError  # noqa: E402
from dataset_preprocessing.core.store import WorkFolder  # noqa: E402
from dataset_preprocessing.core.testing_support import expect_error, run_tests  # noqa: E402


def keys_of(*pairs):
    """Row keys of (file_id, line) pairs."""
    return rows.row_keys([pair[0] for pair in pairs], [pair[1] for pair in pairs])


def test_row_keys_round_trip():
    file_id = np.array([0, 1, 1, 7, 2**31 - 1])
    line = np.array([1, 1, 12_403_136, 5, 2**31 - 1])
    keys = rows.row_keys(file_id, line)
    assert keys.dtype == np.int64 and np.unique(keys).size == keys.size
    back_file_id, back_line = rows.split_row_keys(keys)
    assert back_file_id.tolist() == file_id.tolist() and back_line.tolist() == line.tolist()
    assert back_file_id.dtype == np.int32 and back_line.dtype == np.int32
    # one row: file 3, line 4
    assert rows.row_keys(3, 4) == 3 * 2**32 + 4
    # the order of keys is the order of (file_id, line)
    ordered = keys_of((1, 2), (1, 10), (2, 1))
    assert np.all(np.diff(ordered) > 0)
    # lines count from 1; ids must fit
    expect_error(RowListError, lambda: rows.row_keys(1, 0), "count from 1")
    expect_error(RowListError, lambda: rows.row_keys(-1, 1), "file id")
    expect_error(RowListError, lambda: rows.row_keys(2**31, 1), "file id")
    expect_error(RowListError, lambda: rows.row_keys(1, 2**31), "line number")


def test_contains():
    row_list = keys_of((1, 2), (1, 5), (2, 1), (3, 7))  # sorted, no repeats
    asked = keys_of((1, 5), (1, 1), (3, 7), (2, 2), (1, 2), (3, 8), (0, 9), (2, 1), (1, 5))  # any order, with a repeat
    assert rows.contains(row_list, asked).tolist() == [True, False, True, False, True, False, False, True, True]
    assert rows.contains(row_list, row_list).all()
    assert rows.contains(row_list, np.zeros(0, dtype=np.int64)).tolist() == []
    assert rows.contains(np.zeros(0, dtype=np.int64), asked).tolist() == [False] * 9
    # the same answer as numpy's set membership on random keys
    generator = np.random.default_rng(0)
    some = np.unique(generator.integers(0, 2000, size=500))
    others = generator.integers(-10, 2010, size=3000)
    assert np.array_equal(rows.contains(some, others), np.isin(others, some))


def test_sorted_unique():
    in_order = keys_of((1, 2), (1, 5), (2, 1))
    assert rows.sorted_unique(in_order) is in_order  # nothing to do: the same array comes back
    assert rows.sorted_unique(keys_of((2, 1), (1, 5), (1, 2))).tolist() == in_order.tolist()  # unsorted
    assert rows.sorted_unique(keys_of((1, 2), (1, 5), (1, 5), (2, 1))).tolist() == in_order.tolist()  # a repeat, in order
    assert rows.sorted_unique(keys_of((1, 5), (1, 2), (2, 1), (1, 5))).tolist() == in_order.tolist()
    assert rows.sorted_unique(np.zeros(0, dtype=np.int64)).tolist() == []
    assert rows.sorted_unique(keys_of((4, 4))).tolist() == keys_of((4, 4)).tolist()
    # intersect: unsorted lists with repeats, an empty overlap, one list
    first = keys_of((2, 1), (1, 5), (1, 2), (1, 5), (3, 3))
    second = keys_of((3, 3), (1, 5), (9, 9))
    assert rows.intersect([first, second]).tolist() == keys_of((1, 5), (3, 3)).tolist()
    assert rows.intersect([second, first, first]).tolist() == keys_of((1, 5), (3, 3)).tolist()
    assert rows.intersect([first, keys_of((7, 7))]).tolist() == []
    assert rows.intersect([first]).tolist() == keys_of((1, 2), (1, 5), (2, 1), (3, 3)).tolist()


def test_row_list_round_trip():
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "nested", "kept.parquet")
    given = keys_of((2, 5), (1, 3), (2, 5), (1, 1))  # unsorted, one row twice
    assert rows.write_row_list(path, given) == 3
    read = rows.read_row_list(path)
    assert read.tolist() == keys_of((1, 1), (1, 3), (2, 5)).tolist()
    # the file itself holds file_id and line, as the plan says, so other tools can read it
    table = pq.read_table(path)
    assert table.column_names == ["file_id", "line"]
    assert table.column("file_id").to_pylist() == [1, 1, 2] and table.column("line").to_pylist() == [1, 3, 5]
    # an empty row list is a valid row list
    empty_path = os.path.join(folder, "empty.parquet")
    assert rows.write_row_list(empty_path, np.zeros(0, dtype=np.int64)) == 0
    assert rows.read_row_list(empty_path).size == 0
    expect_error(RowListError, lambda: rows.read_row_list(os.path.join(folder, "absent.parquet")), "no row list")
    assert not [name for name in os.listdir(folder) if ".tmp-" in name]  # no temporary file is left


def test_intersection():
    first = keys_of((1, 1), (1, 2), (1, 3), (2, 1))
    second = keys_of((2, 1), (1, 3), (3, 9), (1, 3))
    third = keys_of((1, 3), (1, 2))
    assert rows.intersect([first]).tolist() == np.sort(first).tolist()
    assert rows.intersect([first, second]).tolist() == keys_of((1, 3), (2, 1)).tolist()
    assert rows.intersect([first, second, third]).tolist() == keys_of((1, 3)).tolist()
    assert rows.intersect([first, keys_of((9, 9))]).size == 0
    expect_error(RowListError, lambda: rows.intersect([]), "empty")


def test_names_resolve_to_row_lists():
    work_folder = WorkFolder(tempfile.mkdtemp())
    # two shards of made-up rows: 'all' is every ingested row
    work_folder.write_shard_rows(0, keys_of((1, 1), (1, 2), (1, 3)))
    work_folder.write_shard_rows(1, keys_of((2, 1), (2, 2)))
    everything = keys_of((1, 1), (1, 2), (1, 3), (2, 1), (2, 2))
    rows.write_row_list(work_folder.filter_row_list("lengths", "basic"), keys_of((1, 1), (1, 3), (2, 2)))
    rows.write_row_list(work_folder.filter_row_list("language", "expected"), keys_of((1, 3), (2, 1), (2, 2)))
    rows.write_row_list(work_folder.subset_row_list("pool"), keys_of((2, 2), (1, 1)))

    assert rows.row_list_path("all", work_folder) is None
    assert rows.row_list_path("lengths/basic", work_folder).endswith("steps/lengths/filters/basic/kept.parquet")
    assert rows.row_list_path("subsets/pool", work_folder).endswith("subsets/pool/kept.parquet")

    assert rows.resolve_row_list("all", work_folder).tolist() == everything.tolist()
    assert rows.resolve_row_list("lengths/basic", work_folder).tolist() == keys_of((1, 1), (1, 3), (2, 2)).tolist()
    assert rows.resolve_row_list(["subsets/pool"], work_folder).tolist() == keys_of((1, 1), (2, 2)).tolist()
    # several names: the rows that are in every one
    both = rows.resolve_row_list(["lengths/basic", "language/expected"], work_folder)
    assert both.tolist() == keys_of((1, 3), (2, 2)).tolist()
    three = rows.resolve_row_list(["all", "lengths/basic", "language/expected", "subsets/pool"], work_folder)
    assert three.tolist() == keys_of((2, 2)).tolist()

    expect_error(RowListError, lambda: rows.resolve_row_list("lengths/absent", work_folder), "filter has not been run")
    expect_error(RowListError, lambda: rows.resolve_row_list("subsets/absent", work_folder), "subset has not been built")
    expect_error(RowListError, lambda: rows.resolve_row_list("lengths", work_folder), "not a row-list name")
    expect_error(RowListError, lambda: rows.resolve_row_list("a/b/c", work_folder), "not a row-list name")
    expect_error(RowListError, lambda: rows.resolve_row_list([], work_folder), "No row list")


if __name__ == "__main__":
    run_tests(globals())
