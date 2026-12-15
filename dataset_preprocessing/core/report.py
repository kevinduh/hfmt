"""The report job of a pipeline, and what it is made of (features/17_dataset_preprocessing, plan §7).

    python -m dataset_preprocessing.core.report <pipeline yaml> [--rows <row list>[,...]] [--sample]

writes, in ``<work folder>/report/``:

    statistics.json    numbers only, for every column of every step that has values: quantiles and
                       mean (numbers), counts per value (flags and labels), what each
                       ``drop_bottom_fraction`` and ``drop_top_fraction`` would keep in total and per
                       corpus; rows per corpus; the numbers of the steps' own sections
    sections.json      what each step adds through ``Step.report_sections``, as HTML with its charts
                       inside; the step's page of the report server shows it
    figures/*.png      those charts as files

The pages themselves (one per step: its columns, filters to try, the rows they cut) are served by
``core/report_server.py`` from the columns in the work folder; this job makes what takes long and
does not change with the filters that are tried.

A step's section may hold rows of the data (``ReportContext.text_of``); the two json files stay in
the work folder with everything else, out of version control.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import html
import io
import os
import re
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from dataset_preprocessing.core import filtering
from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write_bytes, atomic_write_json
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR, ConfigError, PipelineConfig, load_pipeline, save_resolved
from dataset_preprocessing.core.store import StoreError, Table, WorkFolder, load_table

if TYPE_CHECKING:
    from dataset_preprocessing.core.step import Step

QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
THRESHOLD_FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
LABELS_SHOWN = 30  # a label column's most frequent values; the rest are counted together
OTHER_VALUES = "(other values)"


@dataclass
class ReportSection:
    """A step-specific addition to the report page: some HTML, numbers for ``statistics.json``, and charts.

    ``figures`` maps a file name (without extension) to a matplotlib figure; each is saved under
    ``figures/`` and embedded below the section's HTML. The page shows a step's sections as they are,
    under the step's name.
    """

    title: str
    html: str = ""
    statistics: Optional[Dict[str, Any]] = None
    figures: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportContext:
    """What a step's ``report_sections`` gets: the rows the report is on, with every step's columns."""

    pipeline: PipelineConfig
    step: "Step"
    table: Table
    out_dir: str

    @property
    def work_folder(self) -> WorkFolder:
        return WorkFolder(self.pipeline.work_folder)

    def text_of(self, keys: np.ndarray) -> Dict[int, Tuple[str, str]]:
        """The source and target text of the given rows, by row key."""
        return text_of_rows(self.pipeline, keys)


def text_of_rows(pipeline: PipelineConfig, keys: np.ndarray) -> Dict[int, Tuple[str, str]]:
    """The source and target text of the given rows of a pipeline, by row key. Only the shards that hold one are read."""
    work_folder = WorkFolder(pipeline.work_folder)
    wanted, texts = rows_module.sorted_unique(keys), {}
    for shard in work_folder.shard_indices():
        if len(texts) == wanted.size:
            break
        shard_keys = work_folder.read_shard_rows(shard)
        positions = np.flatnonzero(rows_module.contains(wanted, shard_keys))
        if positions.size == 0:
            continue
        source = work_folder.read_shard_text(shard, pipeline.source_language)
        target = work_folder.read_shard_text(shard, pipeline.target_language)
        for position in positions.tolist():
            texts[int(shard_keys[position])] = (source[position], target[position])
    return texts


# ----------------------------------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------------------------------


def _plain_number(value: Any) -> Any:
    """A numpy scalar as a Python number that JSON can hold; NaN becomes None."""
    value = value.item() if isinstance(value, np.generic) else value
    return None if isinstance(value, float) and value != value else value


@dataclass
class CorpusIndex:
    """The corpus of every row as a small number, so that rows per corpus is a count of numbers.

    Counting 27 million corpus names takes 8.5 seconds and a report does it about a hundred times;
    counting their numbers takes a fraction of a second.
    """

    names: List[str]  # in the order the corpora first appear in the rows (ingest order)
    codes: np.ndarray  # per row: the position of its corpus in ``names``

    @staticmethod
    def of_names(corpus: np.ndarray) -> "CorpusIndex":
        """From the corpus name of every row."""
        names, first, codes = np.unique(np.asarray(corpus).astype(str), return_index=True, return_inverse=True)
        return CorpusIndex._in_order_of_appearance([str(name) for name in names], first, codes)

    @staticmethod
    def of_table(table: Table) -> "CorpusIndex":
        """From a table: its rows' file ids stand for their corpora, which is much faster than their names."""
        _, first, codes = np.unique(table.file_id, return_index=True, return_inverse=True)
        return CorpusIndex._in_order_of_appearance([str(table.corpus[position]) for position in first], first, codes)

    @staticmethod
    def _in_order_of_appearance(names: List[str], first: np.ndarray, codes: np.ndarray) -> "CorpusIndex":
        order = np.argsort(first, kind="stable")
        position = np.empty(order.size, dtype=np.int64)
        position[order] = np.arange(order.size)
        return CorpusIndex([names[index] for index in order], position[codes.reshape(-1)])

    def select(self, mask: np.ndarray) -> "CorpusIndex":
        """The same index for the rows where ``mask`` is true."""
        return CorpusIndex(self.names, self.codes[mask])

    def counts(self, mask: Optional[np.ndarray] = None) -> Dict[str, int]:
        """Rows per corpus name, optionally only the rows where ``mask`` is true. A corpus without rows is left out."""
        counted = np.bincount(self.codes if mask is None else self.codes[mask], minlength=len(self.names))
        return {name: int(count) for name, count in zip(self.names, counted) if count}


def corpus_counts(corpus: Union[np.ndarray, CorpusIndex], mask: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Rows per corpus name, optionally only the rows where ``mask`` is true."""
    index = corpus if isinstance(corpus, CorpusIndex) else CorpusIndex.of_names(corpus)
    return index.counts(mask)


def number_statistics(values: np.ndarray) -> Dict[str, Any]:
    """Quantiles, mean and counts of a numeric column's values (NaN is counted, then left out)."""
    is_number = ~np.isnan(values) if values.dtype.kind == "f" else np.ones(values.size, dtype=bool)
    numbers = values[is_number]
    statistics: Dict[str, Any] = {"with_value": int(values.size), "not_a_number": int(values.size - numbers.size)}
    if numbers.size:
        statistics["mean"] = _plain_number(np.mean(numbers.astype(np.float64)))
        statistics["quantiles"] = {
            f"{quantile:g}": _plain_number(value) for quantile, value in zip(QUANTILES, np.quantile(numbers, QUANTILES))
        }
    return statistics


def label_statistics(values: np.ndarray) -> Dict[str, Any]:
    """How often each value of a label or flag column occurs, most frequent first."""
    if values.dtype == object:
        names, counts = np.unique(values.astype(str), return_counts=True)
    else:  # a flag or a number: count the values first, then name the few that are distinct
        distinct, counts = np.unique(values, return_counts=True)
        names = distinct.astype(str)
    order = np.lexsort((names, -counts))
    counted = {str(names[index]): int(counts[index]) for index in order[:LABELS_SHOWN]}
    rest = int(counts[order[LABELS_SHOWN:]].sum())
    if rest:
        counted[OTHER_VALUES] = rest
    return {"with_value": int(values.size), "distinct_values": int(names.size), "counts": counted}


def threshold_table(values: np.ndarray, corpus: Union[np.ndarray, CorpusIndex]) -> List[Dict[str, Any]]:
    """What ``drop_bottom_fraction`` and ``drop_top_fraction`` would keep of these rows, for a range of fractions.

    One entry per fraction: the threshold each resolves to (exactly as the filter resolves it) and the
    rows it keeps, in total and per corpus. NaN values are left out.
    """
    is_number = ~np.isnan(values) if values.dtype.kind == "f" else np.ones(values.size, dtype=bool)
    index = corpus if isinstance(corpus, CorpusIndex) else CorpusIndex.of_names(corpus)
    values, index = values[is_number], index.select(is_number)
    if values.size == 0:
        return []
    ranked = np.sort(values)
    table = []
    for fraction in THRESHOLD_FRACTIONS:
        rows_to_drop = filtering.rows_in_fraction(fraction, ranked.size)
        at_least = filtering.bottom_threshold(ranked, rows_to_drop)
        at_most = filtering.top_threshold(ranked, rows_to_drop)
        table.append(
            {
                "fraction": fraction,
                "drop_bottom_fraction": {
                    "at_least": at_least,
                    "kept": int((values >= at_least).sum()),
                    "kept_per_corpus": index.counts(values >= at_least),
                },
                "drop_top_fraction": {
                    "at_most": at_most,
                    "kept": int((values <= at_most).sum()),
                    "kept_per_corpus": index.counts(values <= at_most),
                },
            }
        )
    return table


def quantile_table(column_statistics: Dict[str, Any]) -> Tuple[List[str], List[Any]]:
    """The quantiles of a numeric column as one table line: ``(headings, values)``.

    The headings name each point (smallest, 1 %, ..., median, ..., largest) and the mean comes last.
    """
    headings: List[str] = []
    values: List[Any] = []
    for name, value in column_statistics["quantiles"].items():
        share = float(name)
        headings.append("smallest" if share == 0 else "largest" if share == 1 else "median" if share == 0.5 else f"{100 * share:g} %")
        values.append(value)
    return headings + ["mean"], values + [column_statistics["mean"]]


# ----------------------------------------------------------------------------------------------
# Charts as pictures (for the sections a step adds)
# ----------------------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")  # no display: reports are written by batch jobs
    import matplotlib.pyplot as pyplot

    return pyplot


def _plain_count(value: float, _position: Any = None) -> str:
    """A tick label for a count or a value: written out, with thousands separators (4,000,000, not 0.4 and 1e7)."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.6g}"


def _written_out(axis) -> None:
    """Make an axis show its numbers written out: no scientific notation, no offset in a corner."""
    from matplotlib.ticker import FuncFormatter

    axis.set_major_formatter(FuncFormatter(_plain_count))


def histogram_edges(numbers: np.ndarray) -> np.ndarray:
    """The bar edges of a histogram of ``numbers`` (no NaN, not empty).

    The bars cover the central 99.8 % of the values. Whole numbers get bars that each cover the same
    count of whole values (1, or a few when the range is wide), so that no bar is taller only
    because it happens to cover one value more than its neighbour.
    """
    low, high = (float(value) for value in np.quantile(numbers, [0.001, 0.999]))
    if low == high:
        low, high = float(numbers.min()), float(numbers.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    if numbers.dtype.kind in "iu":
        width = max(1, int(np.ceil((np.ceil(high) - np.floor(low) + 1) / 60)))
        return np.arange(np.floor(low) - 0.5, np.ceil(high) + width + 0.5, width)
    return np.linspace(low, high, 61)


def rows_outside(numbers: np.ndarray, edges: np.ndarray) -> int:
    """How many of the numbers lie outside the bars of a histogram with these edges."""
    return int(((numbers < edges[0]) | (numbers > edges[-1])).sum())


def histogram_figure(values: np.ndarray, title: str, thresholds: Sequence[Tuple[str, float]] = (), value_label: str = ""):
    """A histogram of a numeric column, with a line at each of the filter's thresholds.

    The horizontal range is the central 99.8 % of the values, so a few extreme rows do not flatten
    the picture; the title says how many rows fall outside it. ``value_label`` names the horizontal
    axis (what the values are, with their unit); the vertical axis is the number of rows.
    """
    pyplot = _pyplot()
    numbers = values[~np.isnan(values)] if values.dtype.kind == "f" else values
    figure, axes = pyplot.subplots(figsize=(8, 3.6))
    if numbers.size:
        edges = histogram_edges(numbers)
        axes.hist(numbers, bins=edges, color="#4c78a8")
        outside = rows_outside(numbers, edges)
        if outside:
            title += f"  ({outside:,} rows outside the range shown)"
    for operator, threshold in thresholds:
        axes.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.5)
        axes.annotate(f"{operator.replace('_', ' ')} {_format(threshold)}", (threshold, 1), xycoords=("data", "axes fraction"),
                      rotation=90, va="top", ha="right", fontsize=8, color="#d62728")
    axes.set_title(title, fontsize=10)
    axes.set_xlabel(value_label or title, fontsize=9)
    axes.set_ylabel("number of rows", fontsize=9)
    _written_out(axes.yaxis)
    _written_out(axes.xaxis)
    figure.tight_layout()
    return figure


def bar_figure(
    counts: Dict[str, int],
    title: str,
    second: Optional[Dict[str, int]] = None,
    labels: Tuple[str, str] = ("", ""),
    category_label: str = "",
):
    """Horizontal bars of row counts by name; with ``second``, each bar is stacked (e.g. kept and dropped).

    The horizontal axis is the number of rows, written out; each bar also carries its number, so a
    bar too short to see can still be read. ``category_label`` names the vertical axis.
    """
    pyplot = _pyplot()
    names = list(counts)[::-1]
    figure, axes = pyplot.subplots(figsize=(8, max(2.2, 0.28 * len(names) + 1.2)))
    first_values = [counts[name] for name in names]
    axes.barh(names, first_values, color="#4c78a8", label=labels[0] or None)
    totals = list(first_values)
    if second is not None:
        second_values = [second.get(name, 0) for name in names]
        axes.barh(names, second_values, left=first_values, color="#c7c7c7", label=labels[1] or None)
        totals = [first + other for first, other in zip(first_values, second_values)]
        # above the chart on the right, where it covers neither a bar nor the number after it
        axes.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
    for position, total in enumerate(totals):
        axes.annotate(f"{total:,}", (total, position), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    axes.set_xlim(0, max(totals + [1]) * 1.14)  # room for the number after the longest bar
    axes.set_title(title, fontsize=10, loc="left" if second is not None else "center")  # the legend sits on the right
    axes.set_xlabel("number of rows", fontsize=9)
    if category_label:
        axes.set_ylabel(category_label, fontsize=9)
    _written_out(axes.xaxis)
    axes.tick_params(axis="y", labelsize=8)
    axes.tick_params(axis="x", labelsize=8)
    figure.tight_layout()
    return figure


def _save_figure(figure, out_dir: str, name: str) -> Tuple[str, str]:
    """Save a figure as ``figures/<name>.png``; return its relative path and an ``<img>`` that embeds it."""
    pyplot = _pyplot()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    pyplot.close(figure)
    relative_path = os.path.join("figures", re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".png")
    atomic_write_bytes(os.path.join(out_dir, relative_path), buffer.getvalue())
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return relative_path, f'<img alt="{html.escape(name)}" src="data:image/png;base64,{encoded}">'


# ----------------------------------------------------------------------------------------------
# HTML for a step's section
# ----------------------------------------------------------------------------------------------


def _format(value: Any) -> str:
    """A number as a report shows it: thousands separators for whole numbers, four significant figures otherwise."""
    value = _plain_number(value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.0f}" if value == int(value) and abs(value) >= 1000 else f"{value:.4g}"
    return str(value)


def html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], text_columns: Sequence[int] = (0,), sentence_columns: Sequence[int] = ()) -> str:
    """An HTML table. Every cell is escaped; ``text_columns`` are left-aligned, ``sentence_columns`` wrap."""

    def cell(tag: str, index: int, value: Any) -> str:
        style = "sentence" if index in sentence_columns else "text" if index in text_columns else ""
        content = html.escape(value if isinstance(value, str) else _format(value))
        return f'<{tag} class="{style}">{content}</{tag}>' if style else f"<{tag}>{content}</{tag}>"

    lines = ["<table>", "<tr>" + "".join(cell("th", index, header) for index, header in enumerate(headers)) + "</tr>"]
    lines.extend("<tr>" + "".join(cell("td", index, value) for index, value in enumerate(row)) + "</tr>" for row in rows)
    lines.append("</table>")
    return "\n".join(lines)


def parse_row_list_names(text: str) -> List[str]:
    """``a,b`` on the command line: one row-list name or several, separated by commas."""
    names = [name.strip() for name in text.split(",") if name.strip()]
    if not names:
        raise ConfigError("--rows: expected a row-list name, or several separated by commas.")
    return names


# ----------------------------------------------------------------------------------------------
# The report job
# ----------------------------------------------------------------------------------------------


class ReportError(Exception):
    """A report that cannot be written: no rows, or no step with values."""


def write_report(pipeline: PipelineConfig, rows: Union[None, str, Sequence[str]] = None, steps_dir: str = DEFAULT_STEPS_DIR) -> str:
    """Write ``statistics.json`` and ``sections.json`` of a pipeline, on the rows of a row list (default: all).

    Returns the folder they are in.
    """
    from dataset_preprocessing.core.step import NUMBER, load_step

    out_dir = WorkFolder(pipeline.work_folder).report_dir
    steps = [load_step(step_config, pipeline, steps_dir) for step_config in pipeline.steps]
    offered = [(step, name) for step in steps for name in step.report_columns()]
    table: Table = load_table(pipeline, [name for _, name in offered], rows=rows)
    if len(table) == 0:
        raise ReportError("The input row list holds no rows.")
    offered = [(step, name) for step, name in offered if table.present[name].any()]
    if not offered:
        raise ReportError(f"No step of pipeline '{pipeline.name}' has values for these rows yet. Run a step's compute first.")

    corpus_index = CorpusIndex.of_table(table)
    corpus_rows = np.bincount(corpus_index.codes, minlength=len(corpus_index.names))
    statistics: Dict[str, Any] = {
        "pipeline": pipeline.name,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "input": [rows] if isinstance(rows, str) else list(rows) if rows is not None else ["all"],
        "rows": {"input": len(table)},
        "per_corpus": {name: {"input": int(count)} for name, count in zip(corpus_index.names, corpus_rows)},
        "columns": {},
    }
    for step, name in offered:
        values, present = table.columns[name], table.present[name]
        kind = step.column_kind(name, values)
        if kind == NUMBER:
            numbers = number_statistics(values[present])
            numbers["thresholds"] = threshold_table(values[present], corpus_index.select(present))
        else:
            numbers = label_statistics(values[present])
        statistics["columns"][name] = {"kind": kind, **numbers}

    sections: Dict[str, List[Dict[str, str]]] = {}
    additions: Dict[str, Dict[str, Any]] = {}
    for step in steps:
        for section in step.report_sections(ReportContext(pipeline, step, table, out_dir)):
            figures = "".join(_save_figure(figure, out_dir, figure_name)[1] for figure_name, figure in section.figures.items())
            sections.setdefault(step.name, []).append({"title": section.title, "html": section.html + figures})
            if section.statistics is not None:
                additions.setdefault(step.name, {})[section.title] = section.statistics
    if additions:
        statistics["additions"] = additions
    atomic_write_json(os.path.join(out_dir, "statistics.json"), statistics)
    atomic_write_json(os.path.join(out_dir, "sections.json"), sections)
    return out_dir


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.report <pipeline yaml> [--rows <row list>[,...]] [--sample]``."""
    from dataset_preprocessing.core.step import StepError

    parser = argparse.ArgumentParser(prog="python -m dataset_preprocessing.core.report")
    parser.add_argument("pipeline_yaml")
    parser.add_argument("--rows", default=None, help="a row list, or several separated by commas; default: all")
    parser.add_argument("--sample", action="store_true", help="address the sample (also: SAMPLE=1)")
    options = parser.parse_args(arguments)
    try:
        pipeline = load_pipeline(options.pipeline_yaml, sample=True if options.sample else None)
        out_dir = write_report(pipeline, None if options.rows is None else parse_row_list_names(options.rows))
    except (ConfigError, ReportError, StoreError, StepError, rows_module.RowListError) as error:
        print(f"report: {error}", file=sys.stderr)
        return 1
    save_resolved(pipeline)
    print(f"Report of pipeline '{pipeline.name}': statistics.json and sections.json in {out_dir}")
    print(f"The pages: bash dataset_preprocessing/launch.sh serve {options.pipeline_yaml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
