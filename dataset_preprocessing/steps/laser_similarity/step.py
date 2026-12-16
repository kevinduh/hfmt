"""The cosine similarity of the two sides' LASER embeddings
(features/17_dataset_preprocessing, plan §4; evidence 3.5).

Plain cosine, not the margin score that mining uses: the margin needs each side's nearest
neighbours in the whole corpus. Half the rows (CCMatrix, WikiMatrix) were selected with LASER in
the first place, so the score is one more column, not a condition for any other step.

The model is LASER2 (``laser_encoders``), one encoder for both languages. It is a recurrent
network without an input limit, so there is no truncation column.

The step runs in its own environment (``environment.yaml``: ``laser_encoders``, fairseq and an
older Python), which is imported inside ``compute``: filters and reports of this step run in the
CPU environment. See README.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Sequence

import numpy as np

from dataset_preprocessing.core import scoring
from dataset_preprocessing.core.step import Column, ShardRows, Step, StepError

if TYPE_CHECKING:
    from dataset_preprocessing.core.report import ReportContext, ReportSection

# batch_tokens: the tokens of one batch, as LASER's own embedding script sets them. laser_encoders
# itself encodes one sentence at a time unless told otherwise.
STEP_SETTINGS = {"model": "laser2", "batch_tokens": 12000}
FILTER_SETTINGS = {}
FINGERPRINT_SETTINGS = ["model"]

MODELS = ("laser2",)  # laser3 has one encoder per language and does not cover Japanese or Chinese


class LaserSimilarityStep(Step):
    """The cosine similarity of the source's and the target's LASER embedding."""

    columns = {
        "cosine": Column("float32", "cosine similarity of the two sides' LASER embeddings; no value when a side has no text"),
    }
    _model: Any = None  # loaded once per process, at the first compute call

    def check_compute(self) -> None:
        """Before the compute's jobs are submitted: the model is one the step knows."""
        if self.settings["model"] not in MODELS:
            raise StepError(f"Step '{self.name}': model must be one of {', '.join(MODELS)}, got {self.settings['model']!r}.")

    def model(self) -> Any:
        """The tokenizer and encoder, downloaded into ``~/.cache/laser_encoders`` when not there, and loaded once per process."""
        if self._model is None:
            from laser_encoders import LaserEncoderPipeline

            self.check_compute()
            pipeline = LaserEncoderPipeline(laser=str(self.settings["model"]))
            pipeline.encoder.max_tokens = int(self.settings["batch_tokens"])  # batches by tokens,
            pipeline.encoder.max_sentences = None  # not of one sentence, which is the library's default
            self._model = pipeline
        return self._model

    def embeddings(self, texts: Sequence[str]) -> np.ndarray:
        """One embedding per text."""
        return self.model().encode_sentences(list(texts))

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        with_text = scoring.positions_with_text(rows)
        cosines: List[float] = []
        if with_text:
            source = self.embeddings([rows.source[position] for position in with_text])
            target = self.embeddings([rows.target[position] for position in with_text])
            cosines = scoring.paired_cosine(source, target).tolist()
        return {"cosine": scoring.scores_of_rows(len(rows), with_text, cosines)}

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """The cosine against length."""
        from dataset_preprocessing.core import report_lengths

        return report_lengths.score_by_length_sections(context, "cosine")
