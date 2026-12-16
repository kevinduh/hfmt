"""Length statistics for the report sections of steps that score a pair
(features/17_dataset_preprocessing, plan §4 "Length statistics in the reports of the quality steps").

Quality models score longer segments lower, and the test set is paragraphs. The steps that score a
pair (``comet_quality``, ``laser_similarity``, ``labse_similarity``) therefore add to their report
page, through ``Step.report_sections``:

    score_by_length_sections(context, "score")    the score by length band (tables and a chart), its rank
                                                   correlation with length, what the step's filters do to
                                                   length, and the length of what each relative threshold keeps
    flag_by_length_sections(context, "input_truncated", ...)
                                                   how often a flag is true: in all, per dataset, per length band

Lengths are characters: the columns of the pipeline's ``length_statistics`` step for the same rows.
When the pipeline has no such step, or it has no value for the rows, the sections that need
lengths are replaced by one that says so.

The pieces (``band_statistics``, ``band_figure``, ``spearman``) are also used by other steps:
``language_id`` shows its label probability by length with them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dataset_preprocessing.core import filtering
from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.report import (
    THRESHOLD_FRACTIONS,
    CorpusIndex,
    ReportSection,
    _pyplot,
    _written_out,
    html_table,
)
from dataset_preprocessing.core.store import WorkFolder

if TYPE_CHECKING:
    from dataset_preprocessing.core.report import ReportContext

LENGTH_STEP_TYPE = "length_statistics"  # the step type whose columns hold the lengths
SIDES = ("source", "target")
ALL_DATASETS = "all datasets"
LOW, HIGH = 0.10, 0.90  # the range shown around the median of a band


# ----------------------------------------------------------------------------------------------
# Lengths of the report's rows
# ----------------------------------------------------------------------------------------------


@dataclass
class Lengths:
    """The lengths of the rows of a report's table, from the pipeline's ``length_statistics`` step."""

    step: str  # the name of that step in the pipeline
    characters: Dict[str, np.ndarray]  # side -> characters per row
    ratio: np.ndarray  # source characters divided by target characters; NaN when a side is empty
    present: np.ndarray  # the rows that have lengths


def lengths_of(context: "ReportContext") -> Optional[Lengths]:
    """The lengths of the report's rows, or None when the pipeline has no ``length_statistics`` step with values for them."""
    step = next((one for one in context.pipeline.steps if one.type == LENGTH_STEP_TYPE), None)
    if step is None:
        return None
    names = {side: f"{step.name}.{side}_characters" for side in SIDES}
    ratio_name = f"{step.name}.length_ratio"
    table = context.table
    if any(name not in table.columns for name in (*names.values(), ratio_name)):
        return None
    present = table.present[names["source"]] & table.present[names["target"]] & table.present[ratio_name]
    if not present.any():
        return None
    return Lengths(step.name, {side: table.columns[name] for side, name in names.items()}, table.columns[ratio_name], present)


def no_lengths_section(context: "ReportContext", title: str) -> ReportSection:
    """What a step's page shows in place of its length statistics when there are no lengths."""
    step = next((one.name for one in context.pipeline.steps if one.type == LENGTH_STEP_TYPE), None)
    reason = (
        f"The pipeline has no step of type {LENGTH_STEP_TYPE}."
        if step is None
        else f"Step {step} has no lengths for these rows. Run its compute on them, then the report again."
    )
    return ReportSection(title, f"<p>Not shown: {reason}</p>", {"shown": False, "reason": reason})


# ----------------------------------------------------------------------------------------------
# Bands, per-band statistics, rank correlation
# ----------------------------------------------------------------------------------------------


def band_labels(edges: Sequence[int]) -> List[str]:
    """The names of the bands that the edges make: ``up to 10``, ``11 to 20``, ..., ``over 320``."""
    labels = [f"up to {edges[0]:,}"]
    labels += [f"{low + 1:,} to {high:,}" for low, high in zip(edges, edges[1:])]
    return labels + [f"over {edges[-1]:,}"]


def band_of(lengths: np.ndarray, edges: Sequence[int]) -> np.ndarray:
    """The band of every length: 0 for a length up to the first edge, ..., ``len(edges)`` above the last."""
    return np.searchsorted(np.asarray(edges), lengths, side="left")


def _number(value: Any) -> Optional[float]:
    value = float(value)
    return None if math.isnan(value) else value


def band_statistics(values: np.ndarray, lengths: np.ndarray, edges: Sequence[int]) -> List[Dict[str, Any]]:
    """Per length band: its rows, their share of all rows, and the mean, median, 10th and 90th percentile of the values.

    ``values`` hold no NaN. A band without rows has counts of 0 and no statistics.
    """
    bands = band_of(lengths, edges)
    statistics = []
    for band, label in enumerate(band_labels(edges)):
        of_band = values[bands == band]
        entry: Dict[str, Any] = {"band": label, "rows": int(of_band.size), "share": of_band.size / values.size if values.size else 0.0}
        if of_band.size:
            low, median, high = np.quantile(of_band, [LOW, 0.5, HIGH])
            entry.update(mean=_number(np.mean(of_band.astype(np.float64))), low=_number(low), median=_number(median), high=_number(high))
        else:
            entry.update(mean=None, low=None, median=None, high=None)
        statistics.append(entry)
    return statistics


def average_ranks(values: np.ndarray) -> np.ndarray:
    """The rank of every value, from 0; equal values share the mean of their ranks."""
    order = np.argsort(values, kind="stable")
    in_order = values[order]
    is_start = np.ones(in_order.size, dtype=bool)
    is_start[1:] = in_order[1:] != in_order[:-1]
    starts = np.flatnonzero(is_start)
    sizes = np.diff(np.append(starts, in_order.size))
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.repeat(starts + (sizes - 1) / 2.0, sizes)
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> Optional[float]:
    """Spearman's rank correlation of two columns without NaN. None for fewer than two rows or a column of one value."""
    if first.size < 2:
        return None
    first_ranks, second_ranks = average_ranks(first), average_ranks(second)
    first_ranks -= first_ranks.mean()
    second_ranks -= second_ranks.mean()
    spread = math.sqrt(float((first_ranks**2).sum()) * float((second_ranks**2).sum()))
    return float((first_ranks * second_ranks).sum() / spread) if spread else None


def percent(share: Optional[float]) -> str:
    """A share as a table shows it: ``12.3 %``."""
    return "" if share is None else f"{100 * share:.1f} %"


# ----------------------------------------------------------------------------------------------
# The chart of a value by length band
# ----------------------------------------------------------------------------------------------


def written_out(value: float) -> str:
    """A number next to a point of a chart: three significant figures, written out (4,500 and 0.00012, never 4.5e+03)."""
    rounded = float(f"{value:.3g}")
    if abs(rounded) >= 1000:
        return f"{rounded:,.0f}"
    return np.format_float_positional(rounded, precision=3, unique=False, fractional=False, trim="-")


def band_figure(statistics: Sequence[Dict[str, Any]], title: str, length_label: str, value_label: str):
    """Per length band: the median as a point with its number, and a line from the 10th to the 90th percentile.

    The horizontal axis names the bands (``length_label`` says of what), the vertical axis is the value.
    """
    pyplot = _pyplot()
    figure, axes = pyplot.subplots(figsize=(8, 3.8))
    shown = [(position, entry) for position, entry in enumerate(statistics) if entry["rows"]]
    for position, entry in shown:
        axes.plot([position, position], [entry["low"], entry["high"]], color="#9ecae9", linewidth=7, solid_capstyle="butt", zorder=1)
        axes.plot([position], [entry["median"]], marker="o", color="#1f4e79", markersize=6, zorder=2)
        axes.annotate(written_out(entry["median"]), (position, entry["median"]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8)
    axes.set_xticks(range(len(statistics)))
    axes.set_xticklabels([entry["band"] for entry in statistics], fontsize=8)
    axes.set_xlim(-0.6, len(statistics) - 0.3)  # room for the number after the last point
    axes.set_title(f"{title}\npoint: median; line: 10 % to 90 % of the rows", fontsize=10)
    axes.set_xlabel(length_label, fontsize=9)
    axes.set_ylabel(value_label, fontsize=9)
    _written_out(axes.yaxis)
    axes.tick_params(axis="y", labelsize=8)
    axes.grid(axis="y", color="#e0e0e0", linewidth=0.6)
    axes.set_axisbelow(True)
    figure.tight_layout()
    return figure


def band_table(statistics: Sequence[Dict[str, Any]], band_heading: str) -> str:
    headers = [band_heading, "rows", "share of rows", "mean", "10 %", "median", "90 %"]
    lines = [
        [entry["band"], entry["rows"], percent(entry["share"]), entry["mean"], entry["low"], entry["median"], entry["high"]]
        for entry in statistics
    ]
    return html_table(headers, lines, text_columns=(0, 2))


# ----------------------------------------------------------------------------------------------
# Sections of a score
# ----------------------------------------------------------------------------------------------


def _usable(context: "ReportContext", column: str) -> Tuple[str, np.ndarray, np.ndarray]:
    """A column of the step: its full name, its values, and the rows that have one that is a number."""
    name = context.step.column_name(column)
    values, present = context.table.columns[name], context.table.present[name]
    return name, values, (present & ~np.isnan(values)) if values.dtype.kind == "f" else present


def score_by_length_sections(context: "ReportContext", column: str) -> List[ReportSection]:
    """Everything a scoring step's page shows about its score and length. ``column``: the score, by its short name."""
    name, values, usable = _usable(context, column)
    if not usable.any():
        return []
    lengths = lengths_of(context)
    if lengths is None or not (usable & lengths.present).any():
        return [no_lengths_section(context, f"{name} by length")]
    rows = usable & lengths.present
    sections = [
        _by_band_section(context, name, values, rows, lengths),
        _correlation_section(context, name, values, rows, lengths),
    ]
    sections += _filter_sections(context, lengths)
    sections.append(_threshold_section(context, name, values, rows, lengths))
    return sections


def _by_band_section(context: "ReportContext", name: str, values: np.ndarray, rows: np.ndarray, lengths: Lengths) -> ReportSection:
    edges = context.pipeline.report.length_bands
    parts, statistics, figures = [], {}, {}
    for side in SIDES:
        of_side = band_statistics(values[rows], lengths.characters[side][rows], edges)
        statistics[f"by_{side}_characters"] = of_side
        parts.append(f"<h4>By {side} length</h4>\n" + band_table(of_side, f"{side} characters"))
        figures[f"{name}_by_{side}_length"] = band_figure(of_side, f"{name} by {side} length", f"{side} length in characters", name)
    return ReportSection(f"{name} by length", "\n".join(parts), {"rows": int(rows.sum()), **statistics}, figures)


def _correlations(values: np.ndarray, lengths: Lengths, rows: np.ndarray) -> Dict[str, Any]:
    with_ratio = rows & ~np.isnan(lengths.ratio)
    return {
        "rows": int(rows.sum()),
        "source_characters": spearman(values[rows], lengths.characters["source"][rows]),
        "target_characters": spearman(values[rows], lengths.characters["target"][rows]),
        "length_ratio": spearman(values[with_ratio], lengths.ratio[with_ratio]),
    }


def _correlation_section(context: "ReportContext", name: str, values: np.ndarray, rows: np.ndarray, lengths: Lengths) -> ReportSection:
    corpus = CorpusIndex.of_table(context.table)
    found = {ALL_DATASETS: _correlations(values, lengths, rows)}
    for code, dataset in enumerate(corpus.names):
        of_dataset = rows & (corpus.codes == code)
        if of_dataset.any():
            found[dataset] = _correlations(values, lengths, of_dataset)
    headers = ["dataset", "rows", "with source length", "with target length", "with length ratio (source ÷ target)"]
    lines = [[dataset, one["rows"], one["source_characters"], one["target_characters"], one["length_ratio"]] for dataset, one in found.items()]
    return ReportSection(f"Rank correlation (Spearman) of {name} with length", html_table(headers, lines), found)


def _length_summary(lengths: Lengths, rows: np.ndarray) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"rows": int(rows.sum())}
    for side in SIDES:
        of_rows = lengths.characters[side][rows]
        median, high = np.quantile(of_rows, [0.5, HIGH]) if of_rows.size else (math.nan, math.nan)
        summary[f"{side}_median"], summary[f"{side}_high"] = _number(median), _number(high)
    return summary


def _filter_sections(context: "ReportContext", lengths: Lengths) -> List[ReportSection]:
    """Per filter of the step that has been run: what it keeps per length band, and the lengths of what it keeps and drops."""
    work_folder = WorkFolder(context.pipeline.work_folder)
    edges = context.pipeline.report.length_bands
    labels = band_labels(edges)
    sections = []
    for filter_config in context.step.config.filters.values():
        try:
            kept_keys = rows_module.resolve_row_list(f"{context.step.name}/{filter_config.name}", work_folder)
            input_keys = rows_module.resolve_row_list(list(filter_config.input), work_folder)
        except rows_module.RowListError:
            continue  # the filter, or one of its inputs, has not been run
        entered = rows_module.contains(input_keys, context.table.keys) & lengths.present
        kept = entered & rows_module.contains(kept_keys, context.table.keys)
        if not entered.any():
            continue
        parts, statistics = [], {}
        for side in SIDES:
            bands = band_of(lengths.characters[side], edges)
            rows_in = np.bincount(bands[entered], minlength=len(labels))
            rows_kept = np.bincount(bands[kept], minlength=len(labels))
            of_side = [
                {"band": label, "rows_in": int(one_in), "rows_kept": int(one_kept), "share_kept": one_kept / one_in if one_in else None}
                for label, one_in, one_kept in zip(labels, rows_in, rows_kept)
            ]
            statistics[f"by_{side}_characters"] = of_side
            parts.append(f"<h4>By {side} length</h4>\n" + html_table(
                [f"{side} characters", "rows in", "rows kept", "share kept"],
                [[one["band"], one["rows_in"], one["rows_kept"], percent(one["share_kept"])] for one in of_side], text_columns=(0, 3),
            ))
        groups = {"input": entered, "kept": kept, "dropped": entered & ~kept}
        statistics["lengths"] = {group: _length_summary(lengths, of_group) for group, of_group in groups.items()}
        parts.append("<h4>Lengths in characters</h4>\n" + html_table(
            ["rows", "count", "source: median", "source: 90 %", "target: median", "target: 90 %"],
            [[group, one["rows"], one["source_median"], one["source_high"], one["target_median"], one["target_high"]]
             for group, one in statistics["lengths"].items()],
        ))
        sections.append(ReportSection(f"Lengths of what the filter {context.step.name}/{filter_config.name} keeps", "\n".join(parts), statistics))
    return sections


def _threshold_section(context: "ReportContext", name: str, values: np.ndarray, rows: np.ndarray, lengths: Lengths) -> ReportSection:
    """Per fraction: the threshold that dropping the lowest or the highest rows resolves to (the filter's own rule),
    the rows it keeps, and the median length of those rows."""
    scores = values[rows]
    source, target = lengths.characters["source"][rows], lengths.characters["target"][rows]
    ranked = np.sort(scores)
    found = []
    for fraction in THRESHOLD_FRACTIONS:
        rows_to_drop = filtering.rows_in_fraction(fraction, ranked.size)
        entry: Dict[str, Any] = {"fraction": fraction}
        for operator, threshold in (
            ("drop_bottom_fraction", filtering.bottom_threshold(ranked, rows_to_drop)),
            ("drop_top_fraction", filtering.top_threshold(ranked, rows_to_drop)),
        ):
            kept = scores >= threshold if operator == "drop_bottom_fraction" else scores <= threshold
            entry[operator] = {
                "threshold": threshold,
                "kept": int(kept.sum()),
                "source_median": _number(np.median(source[kept])),
                "target_median": _number(np.median(target[kept])),
            }
        found.append(entry)
    parts = []
    for operator, heading, threshold_heading in (
        ("drop_bottom_fraction", "Dropping the lowest", f"{name} at least"),
        ("drop_top_fraction", "Dropping the highest", f"{name} at most"),
    ):
        headers = ["share dropped", threshold_heading, "rows kept", "kept rows: median source characters", "kept rows: median target characters"]
        lines = [
            [percent(entry["fraction"]), entry[operator]["threshold"], entry[operator]["kept"], entry[operator]["source_median"], entry[operator]["target_median"]]
            for entry in found
        ]
        parts.append(f"<h4>{heading} ({operator})</h4>\n" + html_table(headers, lines))
    return ReportSection(f"Thresholds on {name} and the length of what they keep", "\n".join(parts), {"rows": int(rows.sum()), "thresholds": found})


# ----------------------------------------------------------------------------------------------
# Sections of a flag (a pair longer than the model's input)
# ----------------------------------------------------------------------------------------------


def flag_by_length_sections(context: "ReportContext", column: str, title: str, true_heading: str) -> List[ReportSection]:
    """How often a flag of the step is true: in all and per dataset, and per length band when there are lengths.

    ``column``: the flag, by its short name. ``true_heading``: the table heading of the rows where it is true.
    """
    name = context.step.column_name(column)
    flags, present = context.table.columns[name].astype(bool), context.table.present[name]
    if not present.any():
        return []
    corpus = CorpusIndex.of_table(context.table)
    datasets = len(corpus.names)
    with_value = np.bincount(corpus.codes[present], minlength=datasets)
    flagged = np.bincount(corpus.codes[present & flags], minlength=datasets)
    per_dataset = {ALL_DATASETS: {"rows": int(with_value.sum()), "true": int(flagged.sum())}}
    per_dataset.update({
        dataset: {"rows": int(rows_of), "true": int(true_of)} for dataset, rows_of, true_of in zip(corpus.names, with_value, flagged) if rows_of
    })
    for one in per_dataset.values():
        one["share"] = one["true"] / one["rows"]
    parts = [html_table(
        ["dataset", "rows with a value", true_heading, "share"],
        [[dataset, one["rows"], one["true"], percent(one["share"])] for dataset, one in per_dataset.items()], text_columns=(0, 3),
    )]
    statistics: Dict[str, Any] = {"per_dataset": per_dataset}
    sections = [ReportSection(title, "", statistics)]
    lengths = lengths_of(context)
    if lengths is None or not (present & lengths.present).any():
        sections.append(no_lengths_section(context, f"{title}, by length"))
    else:
        rows = present & lengths.present
        edges = context.pipeline.report.length_bands
        labels = band_labels(edges)
        for side in SIDES:
            bands = band_of(lengths.characters[side], edges)
            rows_of_band = np.bincount(bands[rows], minlength=len(labels))
            true_of_band = np.bincount(bands[rows & flags], minlength=len(labels))
            of_side = [
                {"band": label, "rows": int(rows_of), "true": int(true_of), "share": true_of / rows_of if rows_of else None}
                for label, rows_of, true_of in zip(labels, rows_of_band, true_of_band)
            ]
            statistics[f"by_{side}_characters"] = of_side
            parts.append(f"<h4>By {side} length</h4>\n" + html_table(
                [f"{side} characters", "rows with a value", true_heading, "share"],
                [[one["band"], one["rows"], one["true"], percent(one["share"])] for one in of_side], text_columns=(0, 3),
            ))
    sections[0].html = "\n".join(parts)
    return sections

