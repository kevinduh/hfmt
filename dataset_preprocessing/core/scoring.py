"""Small helpers shared by the steps that score a pair with a model
(features/17_dataset_preprocessing, plan §4: ``comet_quality``, ``laser_similarity``, ``labse_similarity``).

Nothing here imports a model library: the core runs in every environment. A step imports its own
library inside ``compute`` and passes what these functions need (a tokenizer, embeddings).
"""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

from dataset_preprocessing.core.step import ShardRows

TOKENIZER_BATCH = 10_000  # lines tokenised in one call


def positions_with_text(rows: ShardRows) -> List[int]:
    """The rows whose two sides both have text (more than whitespace). The other rows get no score."""
    return [position for position, (source, target) in enumerate(zip(rows.source, rows.target)) if source.strip() and target.strip()]


def scores_of_rows(rows: int, positions: Sequence[int], scores: Sequence[float]) -> np.ndarray:
    """One score per row: the given scores at the given positions, and no value (NaN) everywhere else."""
    if len(positions) != len(scores):
        raise ValueError(f"{len(scores)} scores for {len(positions)} rows.")
    of_rows = np.full(rows, np.nan, dtype=np.float32)
    if len(positions):
        of_rows[np.asarray(positions, dtype=np.int64)] = np.asarray(scores, dtype=np.float32)
    return of_rows


def token_counts(tokenizer: Any, texts: Sequence[str], special_tokens: bool = False) -> np.ndarray:
    """How many tokens each text has for a Hugging Face tokenizer, without any cut.

    ``special_tokens``: count the tokens the tokenizer puts around a single text as well.
    """
    counts: List[int] = []
    for start in range(0, len(texts), TOKENIZER_BATCH):
        encoded = tokenizer(list(texts[start:start + TOKENIZER_BATCH]), add_special_tokens=special_tokens, truncation=False, verbose=False)
        counts.extend(len(token_ids) for token_ids in encoded["input_ids"])
    return np.asarray(counts, dtype=np.int32)


def paired_cosine(source_vectors: np.ndarray, target_vectors: np.ndarray) -> np.ndarray:
    """The cosine similarity of each source vector with the target vector of the same row.

    A vector of zeros has no direction: its row gets no value (NaN).
    """
    source_vectors = np.asarray(source_vectors, dtype=np.float64)
    target_vectors = np.asarray(target_vectors, dtype=np.float64)
    if source_vectors.shape != target_vectors.shape:
        raise ValueError(f"{source_vectors.shape} source vectors against {target_vectors.shape} target vectors.")
    lengths = np.linalg.norm(source_vectors, axis=1) * np.linalg.norm(target_vectors, axis=1)
    products = (source_vectors * target_vectors).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(lengths > 0, products / lengths, np.nan).astype(np.float32)
