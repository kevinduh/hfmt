"""A quality score per pair from a COMET checkpoint that needs no reference
(features/17_dataset_preprocessing, plan §4; evidence 3.4).

One step directory for all COMET checkpoints: the pipeline yaml has one entry per checkpoint
(``cometkiwi22``, ``cometkiwi23_xl``, ``xcomet_xl``, ``xcomet_xxl``), each naming its ``model``.
The source goes in as ``src`` and the target as ``mt``; only the score is stored (xCOMET also
returns error spans).

COMET joins the target and the source, in that order, into one input and cuts it at the encoder's
limit (512 tokens for the XLM-R encoders). ``input_tokens`` is the length the joined input would
have without the cut, and ``input_truncated`` says that tokens were lost: such a pair is scored
without the end of its source.

The step runs in its own environment (``environment.yaml``): ``unbabel-comet`` cannot share one
with the rest (it needs ``numpy<2`` and ``transformers<5``). ``comet`` and ``torch`` are imported
inside ``compute``, because filters and reports of this step run in the CPU environment.
See README.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

import numpy as np

from dataset_preprocessing.core import scoring
from dataset_preprocessing.core.config import REQUIRED
from dataset_preprocessing.core.step import Column, ShardRows, Step, StepError

if TYPE_CHECKING:
    from dataset_preprocessing.core.report import ReportContext, ReportSection

STEP_SETTINGS = {"model": REQUIRED, "batch_size": 64, "precision": "half"}  # model: the checkpoint's name on the Hugging Face hub
FILTER_SETTINGS = {}
FINGERPRINT_SETTINGS = ["model", "precision"]

HALF, FULL = "half", "full"  # 16-bit floats (on a GPU only) or 32-bit floats


def joined_input(target_tokens: np.ndarray, source_tokens: np.ndarray, pair_special_tokens: int, max_positions: int) -> Tuple[np.ndarray, np.ndarray]:
    """The length of the input COMET builds from each pair, before any cut, and whether COMET cuts it.

    ``target_tokens`` and ``source_tokens``: the tokens of each side, without special tokens.
    ``pair_special_tokens``: the tokens the encoder's tokenizer puts around and between two texts
    (4 for XLM-R: ``<s> target </s></s> source </s>``). ``max_positions``: the encoder's limit.

    COMET first cuts each side alone at ``max_positions - 2`` tokens, its own two special tokens
    included, then joins target and source and keeps the first ``max_positions`` tokens. Tokens are
    lost exactly when the joined input is longer than ``max_positions``: a side that is cut alone
    makes the joined input too long as well.
    """
    tokens = np.asarray(target_tokens, dtype=np.int64) + np.asarray(source_tokens, dtype=np.int64) + pair_special_tokens
    return tokens.astype(np.int32), tokens > max_positions


class CometQualityStep(Step):
    """The score of a reference-free COMET checkpoint, the pair's length in the model's tokens, and whether it was cut."""

    columns = {
        "score": Column("float32", "the model's quality score of the pair; no value when a side has no text"),
        "input_tokens": Column("int32", "the length of the pair in the model's tokens, with the tokens between the sides, before any cut"),
        "input_truncated": Column("bool", "the pair is longer than the model's input: it was scored without the end of its source"),
    }
    _model: Any = None  # loaded once per process, at the first compute call

    def check_compute(self) -> None:
        """Before the compute's jobs are submitted: the precision is one the step knows."""
        if self.settings["precision"] not in (HALF, FULL):
            raise StepError(f"Step '{self.name}': precision must be '{HALF}' or '{FULL}', got {self.settings['precision']!r}.")

    # -- the model -------------------------------------------------------------------------------

    def model(self) -> Any:
        """The checkpoint, downloaded into the Hugging Face cache when it is not there, and loaded once per process."""
        if self._model is None:
            import os

            # The step counts tokens in this process and COMET then starts processes that tokenise too: the
            # tokenizer's own threads must be off before that, or every such process warns and may stall.
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            from comet import download_model, load_from_checkpoint

            self.check_compute()
            model = load_from_checkpoint(download_model(str(self.settings["model"])))
            if self.settings["precision"] == HALF and torch.cuda.is_available():
                model.half()  # 16-bit weights: half the memory; COMET 2.2.7's predict() has no option for it
            model.eval()
            self._model = model
        return self._model

    # -- pass 1 ----------------------------------------------------------------------------------

    def input_lengths(self, rows: ShardRows) -> Tuple[np.ndarray, np.ndarray]:
        """``input_tokens`` and ``input_truncated`` of every row, with the loaded model's tokenizer and limit."""
        encoder = self.model().encoder
        tokenizer = encoder.tokenizer
        return joined_input(
            scoring.token_counts(tokenizer, rows.target),
            scoring.token_counts(tokenizer, rows.source),
            int(tokenizer.num_special_tokens_to_add(pair=True)),
            int(encoder.max_positions),
        )

    def scores(self, sources: Sequence[str], targets: Sequence[str]) -> List[float]:
        """The model's score of every pair: the source as ``src``, the target as ``mt``, in one ``predict`` call."""
        if not sources:
            return []
        import torch

        samples = [{"src": source, "mt": target} for source, target in zip(sources, targets)]
        output = self.model().predict(
            samples, batch_size=int(self.settings["batch_size"]), gpus=1 if torch.cuda.is_available() else 0, progress_bar=False
        )
        return [float(score) for score in output["scores"]]

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        tokens, truncated = self.input_lengths(rows)
        with_text = scoring.positions_with_text(rows)
        scores = self.scores([rows.source[position] for position in with_text], [rows.target[position] for position in with_text])
        return {"score": scoring.scores_of_rows(len(rows), with_text, scores), "input_tokens": tokens, "input_truncated": truncated}

    # -- report ----------------------------------------------------------------------------------

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """The score against length, and how many pairs are longer than the model's input."""
        from dataset_preprocessing.core import report_lengths

        return report_lengths.score_by_length_sections(context, "score") + report_lengths.flag_by_length_sections(
            context, "input_truncated", f"{self.name}: pairs longer than the model's input", "longer than the input"
        )
