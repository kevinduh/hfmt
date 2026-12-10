"""Atomic file writes (features/17_dataset_preprocessing, plan §2).

Every file the pipeline writes is written to a temporary name in the same folder and then renamed,
so a job killed at any moment leaves either the old file or the new one, never half of one.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Callable

import pyarrow as pa
import pyarrow.parquet as pq

TEMPORARY_MARK = ".tmp-"  # part of every temporary file name; readers never open such a file


def atomic_write(path: str, write: Callable[[str], None]) -> None:
    """Call ``write(temporary_path)``, then rename the temporary file to ``path``.

    If writing fails, the temporary file is removed and ``path`` is left as it was.
    """
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    temporary_path = os.path.join(folder, f"{os.path.basename(path)}{TEMPORARY_MARK}{uuid.uuid4().hex}")
    try:
        write(temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def atomic_write_text(path: str, text: str) -> None:
    """Write a text file atomically."""

    def write(temporary_path: str) -> None:
        with open(temporary_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)

    atomic_write(path, write)


def atomic_write_bytes(path: str, content: bytes) -> None:
    """Write a binary file atomically."""

    def write(temporary_path: str) -> None:
        with open(temporary_path, "wb") as handle:
            handle.write(content)

    atomic_write(path, write)


def atomic_write_json(path: str, content: Any) -> None:
    """Write a JSON file atomically (indented, keys in the order given)."""
    atomic_write_text(path, json.dumps(content, indent=2, ensure_ascii=False) + "\n")


def atomic_write_parquet(path: str, table: pa.Table) -> None:
    """Write a Parquet file atomically."""
    atomic_write(path, lambda temporary_path: pq.write_table(table, temporary_path, compression="zstd"))
