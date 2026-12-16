"""The cosine similarity of the two sides' LaBSE embeddings
(features/17_dataset_preprocessing, plan §4; evidence 3.5).

LaBSE is the encoder the Japanese-Chinese papers filter with, and it did not mine CCMatrix and
WikiMatrix as LASER did. It reads at most 256 tokens per side; ``input_truncated`` says that a side
is longer, so its end was not read.

The step runs in its own environment (``environment.yaml``: ``sentence-transformers`` and torch),
which is imported inside ``compute``: filters and reports of this step run in the CPU environment.
See README.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Sequence

import numpy as np

from dataset_preprocessing.core import scoring
from dataset_preprocessing.core.step import Column, ShardRows, Step

if TYPE_CHECKING:
    from dataset_preprocessing.core.report import ReportContext, ReportSection

STEP_SETTINGS = {"model": "sentence-transformers/LaBSE", "batch_size": 256}  # model: the checkpoint's name on the Hugging Face hub
FILTER_SETTINGS = {}
FINGERPRINT_SETTINGS = ["model"]


class LabseSimilarityStep(Step):
    """The cosine similarity of the source's and the target's embedding, and whether a side is longer than the model reads."""

    columns = {
        "cosine": Column("float32", "cosine similarity of the two sides' LaBSE embeddings; no value when a side has no text"),
        "input_truncated": Column("bool", "a side is longer than the model's input (256 tokens): its end was not read"),
    }
    _model: Any = None  # loaded once per process, at the first compute call

    def model(self) -> Any:
        """The encoder, downloaded into the Hugging Face cache when it is not there, and loaded once per process."""
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(str(self.settings["model"]), device="cuda" if torch.cuda.is_available() else "cpu")
        return self._model

    def embeddings(self, texts: Sequence[str]) -> np.ndarray:
        """One embedding per text, of length 1."""
        return self.model().encode(
            list(texts), batch_size=int(self.settings["batch_size"]), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )

    def side_truncated(self, texts: Sequence[str]) -> np.ndarray:
        """Per text: it has more tokens, with the two the model puts around it, than the model reads."""
        model = self.model()
        return scoring.token_counts(model.tokenizer, texts, special_tokens=True) > int(model.max_seq_length)

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        with_text = scoring.positions_with_text(rows)
        cosines: List[float] = []
        if with_text:
            source = self.embeddings([rows.source[position] for position in with_text])
            target = self.embeddings([rows.target[position] for position in with_text])
            cosines = scoring.paired_cosine(source, target).tolist()
        return {
            "cosine": scoring.scores_of_rows(len(rows), with_text, cosines),
            "input_truncated": self.side_truncated(rows.source) | self.side_truncated(rows.target),
        }

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """The cosine against length, and how many pairs have a side longer than the model's input."""
        from dataset_preprocessing.core import report_lengths

        return report_lengths.score_by_length_sections(context, "cosine") + report_lengths.flag_by_length_sections(
            context, "input_truncated", f"{self.name}: pairs with a side longer than the model's input", "a side longer than the input"
        )
