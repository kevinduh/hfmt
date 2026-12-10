"""Reports (features/17_dataset_preprocessing, plan §7).

Every step gets the same report, on its columns alone or with a filter marked in it:

    report.html        everything below on one page, with the charts embedded
    statistics.json    the numbers: counts and distributions only, never text
    figures/*.png      the charts as files
    samples.tsv        sample rows with their text (not written when report.sample_rows is 0)

It shows the rows in, the rows that have a value, the rows kept and dropped (in total and per
corpus), each numeric column's quantiles and histogram with the filter's thresholds marked, each
label column's counts, a threshold table per numeric column (what each ``drop_bottom_fraction`` and
``drop_top_fraction`` would keep, in total and per corpus), and sample rows: random kept rows,
random dropped rows, and the rows nearest each threshold on both sides, which is where a threshold
is judged. A step adds its own sections through ``Step.report_sections``.

Sample rows make a report a data-bearing file. Reports are written only inside the work folder,
which is outside version control, and are never uploaded anywhere.
"""

from __future__ import annotations

import base64
import csv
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
from dataset_preprocessing.core.atomic import atomic_write_bytes, atomic_write_json, atomic_write_text
from dataset_preprocessing.core.config import (
    DEFAULT_STEPS_DIR,
    ConfigError,
    FilterConfig,
    PipelineConfig,
    load_pipeline,
    save_resolved,
)
from dataset_preprocessing.core.filtering import AT_LEAST, AT_MOST, FilterOutcome
from dataset_preprocessing.core.step import NUMBER
from dataset_preprocessing.core.store import StoreError, Table, WorkFolder, load_table

if TYPE_CHECKING:
    from dataset_preprocessing.core.step import Step

QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
THRESHOLD_FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
LABELS_SHOWN = 30  # a label column's most frequent values; the rest are counted together
SAMPLE_SEED = 0  # sample rows are random but the same on every run
OTHER_VALUES = "(other values)"

_STYLE = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; margin: 2em auto; max-width: 1100px;
       padding: 0 1em; color: #1a1a1a; line-height: 1.45; }
h1 { font-size: 1.6em; margin-bottom: 0.2em; } h2 { font-size: 1.25em; margin-top: 2em; border-bottom: 1px solid #ccc; }
h3 { font-size: 1.05em; margin-top: 1.5em; }
table { border-collapse: collapse; margin: 0.6em 0 1em; font-size: 0.9em; }
th, td { border: 1px solid #d0d0d0; padding: 0.25em 0.6em; text-align: right; vertical-align: top; }
th { background: #f0f0f0; } td.text, th.text { text-align: left; }
td.sentence { text-align: left; max-width: 420px; word-break: break-word; }
p.note { color: #555; font-size: 0.9em; } img { max-width: 100%; }
details { margin: 0.4em 0 1em; } summary { cursor: pointer; color: #1a4d8f; }
"""


@dataclass
class ReportSection:
    """A step-specific addition to a report: some HTML, numbers for ``statistics.json``, and charts.

    ``figures`` maps a file name (without extension) to a matplotlib figure; each is saved under
    ``figures/`` and embedded below the section's HTML.
    """

    title: str
    html: str = ""
    statistics: Optional[Dict[str, Any]] = None
    figures: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportContext:
    """What a step's ``report_sections`` gets: the table being reported on and what the filter did to it."""

    pipeline: PipelineConfig
    step: "Step"
    table: Table
    kept: Optional[np.ndarray]  # None when the report is on the columns alone, without a filter
    filter_config: Optional[FilterConfig]
    outcome: Optional[FilterOutcome]
    out_dir: str

    @property
    def work_folder(self) -> WorkFolder:
        return WorkFolder(self.pipeline.work_folder)

    def text_of(self, keys: np.ndarray) -> Dict[int, Tuple[str, str]]:
        """The source and target text of the given rows, by row key."""
        work_folder, wanted, texts = self.work_folder, np.unique(np.asarray(keys, dtype=np.int64)), {}
        for shard in work_folder.shard_indices():
            if len(texts) == wanted.size:
                break
            shard_keys = work_folder.read_shard_rows(shard)
            positions = np.flatnonzero(np.isin(shard_keys, wanted))
            if positions.size == 0:
                continue
            source = work_folder.read_shard_text(shard, self.pipeline.source_language)
            target = work_folder.read_shard_text(shard, self.pipeline.target_language)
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


def corpus_counts(corpus: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Rows per corpus name, optionally only the rows where ``mask`` is true."""
    names, counts = np.unique((corpus if mask is None else corpus[mask]).astype(str), return_counts=True)
    return {str(name): int(count) for name, count in zip(names, counts)}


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
    names, counts = np.unique(values.astype(str), return_counts=True)
    order = np.lexsort((names, -counts))
    counted = {str(names[index]): int(counts[index]) for index in order[:LABELS_SHOWN]}
    rest = int(counts[order[LABELS_SHOWN:]].sum())
    if rest:
        counted[OTHER_VALUES] = rest
    return {"with_value": int(values.size), "distinct_values": int(names.size), "counts": counted}


def threshold_table(values: np.ndarray, corpus: np.ndarray) -> List[Dict[str, Any]]:
    """What ``drop_bottom_fraction`` and ``drop_top_fraction`` would keep of these rows, for a range of fractions.

    One entry per fraction: the threshold each resolves to (exactly as the filter resolves it) and the
    rows it keeps, in total and per corpus. NaN values are left out.
    """
    is_number = ~np.isnan(values) if values.dtype.kind == "f" else np.ones(values.size, dtype=bool)
    values, corpus = values[is_number], corpus[is_number]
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
                    "kept_per_corpus": corpus_counts(corpus, values >= at_least),
                },
                "drop_top_fraction": {
                    "at_most": at_most,
                    "kept": int((values <= at_most).sum()),
                    "kept_per_corpus": corpus_counts(corpus, values <= at_most),
                },
            }
        )
    return table


def _thresholds_of(outcome: Optional[FilterOutcome], column: str) -> List[Tuple[str, float]]:
    """The numeric thresholds a filter put on a column, as ``(at_least | at_most, value)``."""
    if outcome is None:
        return []
    return [
        (condition.resolved_operator, condition.resolved_value)
        for condition in outcome.resolved
        if condition.column == column and condition.resolved_operator in (AT_LEAST, AT_MOST) and condition.resolved_value is not None
    ]


# ----------------------------------------------------------------------------------------------
# Sample rows
# ----------------------------------------------------------------------------------------------


def sample_groups(table: Table, outcome: Optional[FilterOutcome], rows_per_group: int) -> List[Tuple[str, np.ndarray]]:
    """Which rows of the table a report shows as samples: ``(group name, positions in the table)``.

    Without a filter: random rows. With one: random kept rows, random dropped rows, and for each
    numeric threshold the rows nearest to it on the kept side and on the dropped side.
    """
    if rows_per_group <= 0 or len(table) == 0:
        return []
    generator = np.random.default_rng(SAMPLE_SEED)

    def random_rows(positions: np.ndarray) -> np.ndarray:
        chosen = generator.choice(positions, size=min(rows_per_group, positions.size), replace=False)
        return np.sort(chosen)

    everything = np.arange(len(table))
    if outcome is None:
        return [("random rows", random_rows(everything))]
    groups = [("random kept rows", random_rows(everything[outcome.kept])), ("random dropped rows", random_rows(everything[~outcome.kept]))]
    for condition in outcome.resolved:
        if condition.resolved_operator not in (AT_LEAST, AT_MOST) or condition.resolved_value is None:
            continue
        values, threshold = table.columns[condition.column], condition.resolved_value
        usable = table.present[condition.column] & (~np.isnan(values) if values.dtype.kind == "f" else True)
        inside = usable & (values >= threshold if condition.resolved_operator == AT_LEAST else values <= threshold)
        outside = usable & ~inside
        description = f"{condition.column} {condition.resolved_operator.replace('_', ' ')} {_format(threshold)}"
        for name, mask in ((f"nearest to the threshold, passing: {description}", inside), (f"nearest to the threshold, failing: {description}", outside)):
            positions = everything[mask]
            nearest = positions[np.argsort(np.abs(values[positions].astype(np.float64) - threshold), kind="stable")[:rows_per_group]]
            groups.append((name, nearest))
    return [(name, positions) for name, positions in groups if positions.size]


# ----------------------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")  # no display: reports are written by batch jobs
    import matplotlib.pyplot as pyplot

    return pyplot


def histogram_figure(values: np.ndarray, title: str, thresholds: Sequence[Tuple[str, float]] = ()):
    """A histogram of a numeric column, with a line at each of the filter's thresholds.

    The horizontal range is the central 99.8 % of the values, so a few extreme rows do not flatten
    the picture; the title says how many rows fall outside it.
    """
    pyplot = _pyplot()
    numbers = values[~np.isnan(values)] if values.dtype.kind == "f" else values
    figure, axes = pyplot.subplots(figsize=(8, 3.6))
    if numbers.size:
        low, high = np.quantile(numbers, [0.001, 0.999])
        if low == high:
            low, high = float(numbers.min()), float(numbers.max())
        if low == high:
            low, high = low - 0.5, high + 0.5
        whole = numbers.dtype.kind in "iu" and high - low <= 80
        bins = np.arange(np.floor(low) - 0.5, np.ceil(high) + 1.5) if whole else 60
        axes.hist(numbers, bins=bins, range=None if whole else (low, high), color="#4c78a8")
        outside = int(((numbers < low) | (numbers > high)).sum())
        if outside:
            title += f"  ({outside:,} rows outside the range shown)"
    for operator, threshold in thresholds:
        axes.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.5)
        axes.annotate(f"{operator.replace('_', ' ')} {_format(threshold)}", (threshold, 1), xycoords=("data", "axes fraction"),
                      rotation=90, va="top", ha="right", fontsize=8, color="#d62728")
    axes.set_title(title, fontsize=10)
    axes.set_ylabel("rows")
    figure.tight_layout()
    return figure


def bar_figure(counts: Dict[str, int], title: str, second: Optional[Dict[str, int]] = None, labels: Tuple[str, str] = ("", "")):
    """Horizontal bars of counts by name; with ``second``, each bar is stacked (e.g. kept and dropped)."""
    pyplot = _pyplot()
    names = list(counts)[::-1]
    figure, axes = pyplot.subplots(figsize=(8, max(1.6, 0.28 * len(names) + 1.0)))
    first_values = [counts[name] for name in names]
    axes.barh(names, first_values, color="#4c78a8", label=labels[0] or None)
    if second is not None:
        axes.barh(names, [second.get(name, 0) for name in names], left=first_values, color="#c7c7c7", label=labels[1] or None)
        axes.legend(fontsize=8)
    axes.set_title(title, fontsize=10)
    axes.set_xlabel("rows")
    axes.tick_params(axis="y", labelsize=8)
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
# HTML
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


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f} %" if whole else ""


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


def _condition_text(condition) -> str:
    text = f"{condition.operator.replace('_', ' ')} {_format(condition.value) if not isinstance(condition.value, list) else condition.value}"
    if condition.operator in filtering.RELATIVE_OPERATORS:
        resolved = "no value to rank" if condition.resolved_value is None else f"{condition.resolved_operator.replace('_', ' ')} {_format(condition.resolved_value)}"
        text += f"  →  {resolved}"
    return text


# ----------------------------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------------------------


def write_report(
    pipeline: PipelineConfig,
    step: "Step",
    table: Table,
    out_dir: str,
    filter_config: Optional[FilterConfig] = None,
    outcome: Optional[FilterOutcome] = None,
) -> Dict[str, Any]:
    """Write a step's report on ``table`` into ``out_dir``; with ``outcome``, the filter is marked in it.

    ``table`` holds the step's report columns (and any column the filter read) for the rows reported
    on. Returns the content of ``statistics.json``.
    """
    kept = None if outcome is None else outcome.kept
    context = ReportContext(pipeline, step, table, kept, filter_config, outcome, out_dir)
    title = step.name if filter_config is None else f"{step.name} / {filter_config.name}"
    rows_in = len(table)
    statistics: Dict[str, Any] = {
        "pipeline": pipeline.name,
        "step": step.name,
        "filter": None if filter_config is None else filter_config.name,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "rows": {"input": rows_in},
        "per_corpus": {},
        "columns": {},
    }
    body = [f"<h1>{html.escape(title)}</h1>"]
    body.append(
        f'<p class="note">Pipeline {html.escape(pipeline.name)}. Generated {statistics["generated_at"]}. '
        "This report may contain sample rows of the data: keep it inside the work folder.</p>"
    )

    # -- rows in, kept, dropped ----------------------------------------------------------------
    summary_rows: List[List[Any]] = [["rows in", rows_in, ""]]
    if outcome is not None:
        rows_kept = outcome.rows_kept
        statistics["rows"].update({"without_value": outcome.rows_without_value, "kept": rows_kept, "dropped": rows_in - rows_kept})
        summary_rows += [
            ["kept", rows_kept, _share(rows_kept, rows_in)],
            ["dropped", rows_in - rows_kept, _share(rows_in - rows_kept, rows_in)],
            ["without a value in a column the filter reads", outcome.rows_without_value, _share(outcome.rows_without_value, rows_in)],
        ]
    body.append(html_table(["", "rows", "share"], summary_rows))

    if outcome is not None:
        statistics["conditions"] = [condition.as_plain() for condition in outcome.resolved]
        body.append("<h2>Filter</h2>")
        body.append(f'<p class="note">Input: {html.escape(", ".join(filter_config.input))}. All conditions must hold. missing: {filter_config.missing}.</p>')
        if outcome.resolved:
            condition_rows = [[c.column, _condition_text(c), c.rows_passing, _share(c.rows_passing, rows_in)] for c in outcome.resolved]
            body.append(html_table(["column", "condition", "rows passing it alone", "share"], condition_rows, text_columns=(0, 1)))
        settings = dict(filter_config.settings)
        if settings:
            body.append(html_table(["setting", "value"], [[key, str(value)] for key, value in settings.items()], text_columns=(0, 1)))

    # -- per corpus ----------------------------------------------------------------------------
    own_columns = [name for name in step.report_columns() if name in table.columns]
    has_value = np.ones(rows_in, dtype=bool)
    for name in own_columns:
        has_value &= table.present[name]
    statistics["rows"]["with_value"] = int(has_value.sum()) if own_columns else None
    in_per_corpus = corpus_counts(table.corpus)
    value_per_corpus = corpus_counts(table.corpus, has_value)
    kept_per_corpus = corpus_counts(table.corpus, kept) if kept is not None else {}
    corpus_order = list(dict.fromkeys(table.corpus.tolist()))  # ingest order
    corpus_rows = []
    for corpus in corpus_order:
        entry = {"input": in_per_corpus[corpus], "with_value": value_per_corpus.get(corpus, 0)}
        row = [corpus, entry["input"], entry["with_value"]]
        if kept is not None:
            entry["kept"] = kept_per_corpus.get(corpus, 0)
            entry["dropped"] = entry["input"] - entry["kept"]
            row += [entry["kept"], entry["dropped"], _share(entry["kept"], entry["input"])]
        statistics["per_corpus"][corpus] = entry
        corpus_rows.append(row)
    body.append("<h2>Rows per corpus</h2>")
    headers = ["corpus", "rows in", "with a value"] + (["kept", "dropped", "kept share"] if kept is not None else [])
    body.append(html_table(headers, corpus_rows))
    if rows_in:
        if kept is not None:
            figure = bar_figure({c: kept_per_corpus.get(c, 0) for c in corpus_order}, "Rows per corpus",
                                {c: in_per_corpus[c] - kept_per_corpus.get(c, 0) for c in corpus_order}, ("kept", "dropped"))
        else:
            figure = bar_figure({c: in_per_corpus[c] for c in corpus_order}, "Rows per corpus")
        body.append(_save_figure(figure, out_dir, "rows_per_corpus")[1])

    # -- each column ---------------------------------------------------------------------------
    shown_columns = list(dict.fromkeys(own_columns + [name for name in table.columns if name not in own_columns]))
    for name in shown_columns:
        present = table.present[name]
        values, corpus = table.columns[name][present], table.corpus[present]
        kind = step.column_kind(name, table.columns[name])
        body.append(f"<h2>{html.escape(name)}</h2>")
        body.append(f'<p class="note">{_format(int(present.sum()))} of {_format(rows_in)} rows have a value.</p>')
        if kind == NUMBER:
            column_statistics = number_statistics(values)
            column_statistics["kind"] = NUMBER
            thresholds = _thresholds_of(outcome, name)
            if "quantiles" in column_statistics:
                quantile_names = list(column_statistics["quantiles"])
                body.append(html_table(
                    ["mean"] + [f"quantile {q}" for q in quantile_names],
                    [[column_statistics["mean"]] + [column_statistics["quantiles"][q] for q in quantile_names]], text_columns=(),
                ))
                body.append(_save_figure(histogram_figure(values, name, thresholds), out_dir, name)[1])
                column_statistics["thresholds"] = threshold_table(values, corpus)
                body.append(_threshold_table_html(column_statistics["thresholds"], corpus_order))
        else:
            column_statistics = label_statistics(values)
            column_statistics["kind"] = kind
            count_rows = [[value, count, _share(count, int(present.sum()))] for value, count in column_statistics["counts"].items()]
            body.append(html_table(["value", "rows", "share"], count_rows))
            if count_rows:
                body.append(_save_figure(bar_figure(dict(list(column_statistics["counts"].items())[:20]), name), out_dir, name)[1])
        statistics["columns"][name] = column_statistics

    # -- sample rows ---------------------------------------------------------------------------
    samples_path = os.path.join(out_dir, "samples.tsv")
    groups = sample_groups(table, outcome, pipeline.report.sample_rows)
    if groups:
        body.append("<h2>Sample rows</h2>")
        texts = context.text_of(np.concatenate([table.keys[positions] for _, positions in groups]))
        short_names = [name.partition(".")[2] if name.startswith(step.name + ".") else name for name in shown_columns]
        headers = ["group", "file_id", "line", "corpus"] + short_names + ["source", "target"]
        tsv = io.StringIO()
        writer = csv.writer(tsv, delimiter="\t", lineterminator="\n")
        writer.writerow(headers)
        for group, positions in groups:
            group_rows = []
            for position in positions.tolist():
                source, target = texts[int(table.keys[position])]
                values = [_format(table.columns[name][position]) if table.present[name][position] else "" for name in shown_columns]
                group_rows.append([int(table.file_id[position]), int(table.line[position]), str(table.corpus[position])] + values + [source, target])
                writer.writerow([group] + group_rows[-1])
            body.append(f"<h3>{html.escape(group)}</h3>")
            sentence_columns = (len(headers) - 3, len(headers) - 2)
            body.append(html_table(headers[1:], group_rows, text_columns=(2,), sentence_columns=sentence_columns))
        atomic_write_text(samples_path, tsv.getvalue())
    elif os.path.exists(samples_path):
        os.remove(samples_path)  # from an earlier run with sample rows on: no text is left behind

    # -- step-specific additions ---------------------------------------------------------------
    additions = {}
    for section in step.report_sections(context):
        body.append(f"<h2>{html.escape(section.title)}</h2>")
        body.append(section.html)
        for figure_name, figure in section.figures.items():
            body.append(_save_figure(figure, out_dir, figure_name)[1])
        if section.statistics is not None:
            additions[section.title] = section.statistics
    if additions:
        statistics["additions"] = additions

    atomic_write_json(os.path.join(out_dir, "statistics.json"), statistics)
    page = (
        f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>{_STYLE}</style></head>\n<body>\n" + "\n".join(body) + "\n</body></html>\n"
    )
    atomic_write_text(os.path.join(out_dir, "report.html"), page)
    return statistics


def _threshold_table_html(thresholds: List[Dict[str, Any]], corpus_order: Sequence[str]) -> str:
    """The threshold table of a numeric column, with the per-corpus counts folded away."""
    if not thresholds:
        return ""
    rows = [
        [f"{entry['fraction']:g}", entry["drop_bottom_fraction"]["at_least"], entry["drop_bottom_fraction"]["kept"],
         entry["drop_top_fraction"]["at_most"], entry["drop_top_fraction"]["kept"]]
        for entry in thresholds
    ]
    headers = ["fraction", "drop_bottom_fraction: at least", "rows kept", "drop_top_fraction: at most", "rows kept"]
    parts = ["<h3>What a relative filter would keep</h3>", html_table(headers, rows, text_columns=())]
    for key, name in (("drop_bottom_fraction", "drop_bottom_fraction"), ("drop_top_fraction", "drop_top_fraction")):
        corpus_rows = [[corpus] + [entry[key]["kept_per_corpus"].get(corpus, 0) for entry in thresholds] for corpus in corpus_order]
        table = html_table(["corpus"] + [f"{entry['fraction']:g}" for entry in thresholds], corpus_rows)
        parts.append(f"<details><summary>Rows kept per corpus by {name}, for each fraction</summary>{table}</details>")
    return "\n".join(parts)


def run_report(
    pipeline: PipelineConfig,
    step_name: str,
    rows: Union[None, str, Sequence[str]] = None,
    steps_dir: str = DEFAULT_STEPS_DIR,
) -> str:
    """Write a step's report on its columns, without a filter. Returns the report folder.

    ``rows``: a row-list name or several; the default is the step's own ``input``.
    """
    from dataset_preprocessing.core.step import load_step

    step_config = pipeline.step(step_name)
    step = load_step(step_config, pipeline, steps_dir)
    table = load_table(pipeline, step.report_columns(), rows=list(step_config.input) if rows is None else rows)
    out_dir = WorkFolder(pipeline.work_folder).report_dir(step_name)
    write_report(pipeline, step, table, out_dir)
    return out_dir


def parse_row_list_names(text: str) -> List[str]:
    """``a,b`` on the command line: one row-list name or several, separated by commas."""
    names = [name.strip() for name in text.split(",") if name.strip()]
    if not names:
        raise ConfigError("--rows: expected a row-list name, or several separated by commas.")
    return names


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.report <pipeline yaml> <step> [--rows <row list>[,...]] [--sample]``."""
    import argparse

    from dataset_preprocessing.core import rows as rows_module
    from dataset_preprocessing.core.step import StepError

    parser = argparse.ArgumentParser(prog="python -m dataset_preprocessing.core.report")
    parser.add_argument("pipeline_yaml")
    parser.add_argument("step")
    parser.add_argument("--rows", default=None, help="a row list, or several separated by commas; default: the step's input")
    parser.add_argument("--sample", action="store_true", help="address the sample (also: SAMPLE=1)")
    options = parser.parse_args(arguments)
    try:
        pipeline = load_pipeline(options.pipeline_yaml, sample=True if options.sample else None)
        row_lists = None if options.rows is None else parse_row_list_names(options.rows)
        out_dir = run_report(pipeline, options.step, rows=row_lists)
    except (ConfigError, StoreError, StepError, rows_module.RowListError) as error:
        print(f"report: {error}", file=sys.stderr)
        return 1
    save_resolved(pipeline)
    print(f"Report of step '{options.step}' of pipeline '{pipeline.name}': {os.path.join(out_dir, 'report.html')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
