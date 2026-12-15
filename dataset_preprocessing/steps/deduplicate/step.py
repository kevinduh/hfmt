"""Rows whose text is equal: hashes in pass 1, one row per group of equal texts in pass 2
(features/17_dataset_preprocessing, plan §4; evidence 3.2 and A5).

Pass 1 stores nine 64-bit hashes per row: of the pair, the source and the target, each at three
levels of text (``exact``, ``normalised``, ``loose``). Pass 2 is the step's own filter: it groups
its input rows by one of the hashes and keeps some rows of each group, and can also drop rows whose
source or target equals a line of a held-out (dev or test) file.

The step needs no model and runs in the shared CPU environment. See README.md for the parameters.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dataset_preprocessing.core.config import FilterConfig
from dataset_preprocessing.core.step import Column, ShardRows, Step

if TYPE_CHECKING:
    from dataset_preprocessing.core.filtering import FilterOutcome
    from dataset_preprocessing.core.report import CorpusIndex, ReportContext, ReportSection
    from dataset_preprocessing.core.store import Table

STEP_SETTINGS = {}
FILTER_SETTINGS = {"match": "pair", "text": "exact", "keep_per_group": 1, "rank_by": None, "exclude_heldout": []}
FINGERPRINT_SETTINGS = []

MATCHES = ("pair", "source", "target")  # which text must be equal
TEXT_LEVELS = ("exact", "normalised", "loose")  # how the text is compared
PAIR_SEPARATOR = "\n"  # a pair is hashed as the source, a line break, the target; no side holds a line break

# What the report's tables show next to each other, and the bands of its group sizes.
COMPARISONS_SHOWN = (("pair", "exact"), ("pair", "normalised"), ("pair", "loose"), ("source", "exact"), ("target", "exact"))
SIZE_BAND_LAST_SIZES = (1, 2, 3, 5, 10, 100, 1000)  # the largest size of every band but the last
SIZE_BAND_NAMES = ("1", "2", "3", "4 to 5", "6 to 10", "11 to 100", "101 to 1,000", "over 1,000")
EXAMPLE_ROWS_PER_GROUP = 3  # in the report's largest groups: rows of a group that differ as exact pairs


# ----------------------------------------------------------------------------------------------
# Text levels and the hash
# ----------------------------------------------------------------------------------------------


class _LooseCharacters(dict):
    """For ``str.translate``: a digit becomes 0; punctuation, symbols, separators and control characters go."""

    def __missing__(self, code_point: int) -> Any:
        category = unicodedata.category(chr(code_point))
        if category == "Nd":
            replacement: Any = "0"
        elif category[0] in "PSZC":  # punctuation, symbols, separators (spaces), control and format characters
            replacement = None
        else:
            replacement = code_point
        self[code_point] = replacement
        return replacement


_LOOSE_CHARACTERS = _LooseCharacters()


def normalised_text(text: str) -> str:
    """Unicode NFKC, every run of whitespace as one space and none at the ends, case folded."""
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def loose_text(text: str) -> str:
    """The normalised text with every digit replaced by 0 and punctuation, symbols, control characters and whitespace removed.

    This is the cc_net normalisation that text-dedup ships, plus the removal of whitespace, which
    neither Japanese nor Chinese uses between words. Numbers written in kanji are ordinary
    characters and stay as they are.
    """
    return normalised_text(text).translate(_LOOSE_CHARACTERS)


def text_levels(text: str) -> Tuple[str, str, str]:
    """One side at the three levels, in the order of ``TEXT_LEVELS``."""
    normalised = normalised_text(text)
    return text, normalised, normalised.translate(_LOOSE_CHARACTERS)


def text_hash(text: str) -> int:
    """A 64-bit hash of a text that is the same on every machine and in every run.

    The first 8 bytes of BLAKE2b over the UTF-8 text, read as a big-endian whole number. Python's own
    ``hash`` differs from process to process, so it cannot be stored.
    """
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def hash_column(match: str, text: str) -> str:
    """The name of the column that holds the hash for one comparison: ``pair_exact``, ``source_loose``, ..."""
    return f"{match}_{text}"


# ----------------------------------------------------------------------------------------------
# Groups of rows with the same hash
# ----------------------------------------------------------------------------------------------


@dataclass
class Groups:
    """The rows of an array of hashes, grouped: rows with the same hash are one group.

    ``order`` lists the rows group after group; inside a group the best-ranked row comes first
    (without a ranking: the row that comes first in the data). ``starts`` is where each group
    begins in ``order`` and ``sizes`` how many rows it has.
    """

    order: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray

    def position_in_group(self) -> np.ndarray:
        """For every entry of ``order``: 0 for the first row of its group, 1 for the second, ..."""
        return np.arange(self.order.size) - np.repeat(self.starts, self.sizes)

    def beyond(self, rows_per_group: int) -> np.ndarray:
        """Per row: whether it is not among the first ``rows_per_group`` rows of its group."""
        beyond = np.ones(self.order.size, dtype=bool)
        beyond[self.order[self.position_in_group() < rows_per_group]] = False
        return beyond


def group_rows(hashes: np.ndarray, scores: Optional[np.ndarray] = None) -> Groups:
    """Group rows by their hash. Inside a group: the highest score first, then the order of the rows.

    A score that is not a number ranks last.
    """
    if scores is None:
        order = np.argsort(hashes, kind="stable")
    else:
        ranking = np.asarray(scores, dtype=np.float64)
        ranking = np.where(np.isnan(ranking), -np.inf, ranking)
        order = np.lexsort((-ranking, hashes))  # by hash, then by falling score; equal rows stay in their order
    in_order = hashes[order]
    is_start = np.ones(in_order.size, dtype=bool)
    is_start[1:] = in_order[1:] != in_order[:-1]
    starts = np.flatnonzero(is_start)
    return Groups(order=order, starts=starts, sizes=np.diff(np.append(starts, in_order.size)))


# ----------------------------------------------------------------------------------------------
# The filter's parameters and the held-out files
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DeduplicateParameters:
    """The settings of one deduplicate filter, checked."""

    match: str
    text: str
    keep_per_group: int
    rank_by: Optional[str]  # a column of another step, <step>.<column>, or None for the order of the rows
    exclude_heldout: Tuple[Tuple[str, str], ...]  # (source file, target file), paths as the yaml gives them


@dataclass
class HeldoutLines:
    """The lines of the held-out files as hashes: per text level, the sorted hashes of each side."""

    source: Dict[str, np.ndarray]
    target: Dict[str, np.ndarray]
    files: List[Dict[str, Any]]  # per file: its path as configured, its side, how many lines it has


def read_lines(path: str) -> List[str]:
    """The lines of a text file, split on the line feed only, as the shards are."""
    with open(path, encoding="utf-8", newline="\n") as handle:
        lines = handle.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


class DeduplicateStep(Step):
    """Hashes of the pair, the source and the target; a filter that keeps some rows of each group of equal texts."""

    columns = {
        hash_column(match, text): Column("uint64", f"hash of the {match}, {text} text", report=False)
        for match in MATCHES
        for text in TEXT_LEVELS
    }

    # -- pass 1 --------------------------------------------------------------------------------

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        values: Dict[str, List[int]] = {name: [] for name in self.columns}
        for source, target in zip(rows.source, rows.target):
            for text, source_text, target_text in zip(TEXT_LEVELS, text_levels(source), text_levels(target)):
                values[hash_column("pair", text)].append(text_hash(source_text + PAIR_SEPARATOR + target_text))
                values[hash_column("source", text)].append(text_hash(source_text))
                values[hash_column("target", text)].append(text_hash(target_text))
        return {name: np.array(hashes, dtype=np.uint64) for name, hashes in values.items()}

    # -- pass 2 --------------------------------------------------------------------------------

    def parameters(self, filter_config: FilterConfig) -> DeduplicateParameters:
        """The settings of a filter of this step. Fails on a value that cannot be used."""
        from dataset_preprocessing.core.filtering import FilterError

        where = f"Filter '{self.name}/{filter_config.name}'"
        settings = filter_config.settings
        if filter_config.conditions:
            raise FilterError(
                f"{where}: a filter of this step takes no 'keep:' conditions. Put them into a filter of the "
                "column's own step and name that filter in 'input'."
            )
        if settings["match"] not in MATCHES:
            raise FilterError(f"{where}: match must be one of {', '.join(MATCHES)}, got {settings['match']!r}.")
        if settings["text"] not in TEXT_LEVELS:
            raise FilterError(f"{where}: text must be one of {', '.join(TEXT_LEVELS)}, got {settings['text']!r}.")
        if settings["keep_per_group"] < 1:
            raise FilterError(f"{where}: keep_per_group must be at least 1, got {settings['keep_per_group']}.")
        rank_by = settings["rank_by"]
        if rank_by is not None:
            step_name, separator, column = rank_by.partition(".") if isinstance(rank_by, str) else ("", "", "")
            if not separator or not column:
                raise FilterError(f"{where}: rank_by must name a column of another step as <step>.<column>, got {rank_by!r}.")
            known = [step.name for step in self.pipeline.steps]
            if step_name not in known:
                raise FilterError(f"{where}: rank_by names the step '{step_name}', which is not in the pipeline. Steps: {', '.join(known)}.")
        file_pairs = []
        for file_pair in settings["exclude_heldout"]:
            if not isinstance(file_pair, list) or len(file_pair) != 2 or not all(isinstance(path, str) for path in file_pair):
                raise FilterError(f"{where}: exclude_heldout must list file pairs as [source file, target file], got {file_pair!r}.")
            file_pairs.append((file_pair[0], file_pair[1]))
        if file_pairs and self.pipeline.heldout_dir is None:
            raise FilterError(f"{where}: exclude_heldout needs 'heldout_dir' in the pipeline yaml, the folder its files are under.")
        return DeduplicateParameters(settings["match"], settings["text"], settings["keep_per_group"], rank_by, tuple(file_pairs))

    def heldout_path(self, path: str) -> str:
        """Where a held-out file is: under the pipeline's ``heldout_dir``."""
        return os.path.join(self.pipeline.heldout_dir, path)

    def check_filter(self, filter_config: FilterConfig) -> None:
        """Before the filter's job is submitted: its settings can be used and its held-out files exist."""
        from dataset_preprocessing.core.filtering import FilterError

        for file_pair in self.parameters(filter_config).exclude_heldout:
            for path in file_pair:
                if not os.path.isfile(self.heldout_path(path)):
                    raise FilterError(f"Filter '{self.name}/{filter_config.name}': there is no held-out file {self.heldout_path(path)}.")

    def read_heldout(self, file_pairs: Sequence[Tuple[str, str]], levels: Sequence[str] = TEXT_LEVELS) -> HeldoutLines:
        """Hash every line of the held-out files, per side, at the given text levels.

        A line that is empty at a level (at ``exact``: whitespace only) is left out there, so it
        matches no row.
        """
        hashes: Dict[str, Dict[str, List[int]]] = {side: {level: [] for level in levels} for side in ("source", "target")}
        files = []
        for file_pair in file_pairs:
            for side, path in zip(("source", "target"), file_pair):
                lines = read_lines(self.heldout_path(path))
                files.append({"file": path, "side": side, "lines": len(lines)})
                for line in lines:
                    for level, text in zip(TEXT_LEVELS, text_levels(line)):
                        if level in levels and text.strip():
                            hashes[side][level].append(text_hash(text))
        as_arrays = {
            side: {level: np.unique(np.array(found, dtype=np.uint64)) for level, found in of_side.items()}
            for side, of_side in hashes.items()
        }
        return HeldoutLines(source=as_arrays["source"], target=as_arrays["target"], files=files)

    def filter_columns(self, filter_config: FilterConfig) -> List[str]:
        """The hash that is compared, the column the rows are ranked by, and for held-out lines the exact hashes of both sides."""
        parameters = self.parameters(filter_config)
        columns = [self.column_name(hash_column(parameters.match, parameters.text))]
        if parameters.rank_by is not None:
            columns.append(parameters.rank_by)
        if parameters.exclude_heldout:
            columns += [self.column_name(hash_column("source", "exact")), self.column_name(hash_column("target", "exact"))]
        return list(dict.fromkeys(columns))

    def filter(self, table: "Table", filter_config: FilterConfig) -> "FilterOutcome":
        """Keep ``keep_per_group`` rows of every group of input rows with the same hash.

        Rows that equal a held-out line are dropped first, so they never take the place of another
        row of their group. So are rows without a value, when the filter says ``missing: drop``.
        """
        from dataset_preprocessing.core.filtering import FilterError, FilterOutcome

        parameters = self.parameters(filter_config)
        where = f"Filter '{self.name}/{filter_config.name}'"
        has_value = np.ones(len(table), dtype=bool)
        for column in self.filter_columns(filter_config):
            if column not in table.columns:
                raise FilterError(f"The table has no column '{column}'.")
            absent = int((~table.present[column]).sum())
            if absent and filter_config.missing == "stop":
                raise FilterError(
                    f"{where}: {absent:,} of {len(table):,} input rows have no value in '{column}'. "
                    "Run that step on them first, or set 'missing: drop' in the filter to drop them."
                )
            has_value &= table.present[column]

        candidates = has_value.copy()
        details: Dict[str, Any] = {}
        if parameters.exclude_heldout:
            heldout = self.read_heldout(parameters.exclude_heldout, levels=("exact",))
            equals_heldout = np.isin(table.columns[self.column_name(hash_column("source", "exact"))], heldout.source["exact"])
            equals_heldout |= np.isin(table.columns[self.column_name(hash_column("target", "exact"))], heldout.target["exact"])
            equals_heldout &= has_value
            details["rows_equal_to_a_heldout_line"] = int(equals_heldout.sum())
            candidates &= ~equals_heldout

        positions = np.flatnonzero(candidates)
        scores = None
        if parameters.rank_by is not None:
            scores = table.columns[parameters.rank_by]
            if scores.dtype.kind not in "iuf":
                raise FilterError(f"{where}: rank_by names '{parameters.rank_by}', which is not a number.")
            scores = scores[positions]
        groups = group_rows(table.columns[self.column_name(hash_column(parameters.match, parameters.text))][positions], scores)
        kept = np.zeros(len(table), dtype=bool)
        kept[positions[~groups.beyond(parameters.keep_per_group)]] = True
        details["groups"] = int(groups.sizes.size)
        details["largest_group"] = int(groups.sizes.max()) if groups.sizes.size else 0
        details["rows_beyond_keep_per_group"] = int(positions.size - kept.sum())
        return FilterOutcome(kept=kept, resolved=[], rows_without_value=int((~has_value).sum()), details=details)

    # -- report --------------------------------------------------------------------------------

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """Group sizes, repeated rows per dataset, pairs shared between datasets, held-out matches, the largest loose groups."""
        from dataset_preprocessing.core.report import CorpusIndex
        from dataset_preprocessing.core.store import load_table

        names = {(match, text): self.column_name(hash_column(match, text)) for match in MATCHES for text in TEXT_LEVELS}
        table = load_table(context.pipeline, list(names.values()), rows=context.table.keys)
        hashed = table.present[names["pair", "exact"]]
        if not hashed.any():
            return []
        corpus = CorpusIndex.of_table(table).select(hashed)
        hashes = {comparison: table.columns[name][hashed] for comparison, name in names.items()}
        keys = table.keys[hashed]
        rows = int(keys.size)

        summaries: Dict[Tuple[str, str], Dict[str, Any]] = {}
        shared: List[Dict[str, Any]] = []
        largest: List[Dict[str, Any]] = []
        for comparison, values in hashes.items():
            groups = group_rows(values)
            summaries[comparison] = _summary_of(groups, corpus)
            if comparison == ("pair", "exact"):
                shared = _shared_between_datasets(groups, corpus)
            if comparison == ("pair", "loose") and context.pipeline.report.sample_rows:
                largest = _largest_groups(groups, hashes["pair", "exact"], keys, context.pipeline.report.sample_rows)

        sections = [
            _comparisons_section(summaries, rows),
            _group_sizes_section(summaries),
            _datasets_section(summaries, corpus),
            _shared_section(shared),
        ]
        file_pairs = list(dict.fromkeys(
            tuple(file_pair) for filter_config in self.config.filters.values() for file_pair in filter_config.settings["exclude_heldout"]
        ))
        if file_pairs:
            sections.append(self._heldout_section(file_pairs, hashes, corpus))
        if largest:
            sections.append(_largest_groups_section(largest, context, corpus, keys))
        return sections

    def _heldout_section(self, file_pairs: Sequence[Tuple[str, str]], hashes: Dict[Tuple[str, str], np.ndarray], corpus: "CorpusIndex") -> "ReportSection":
        """Per dataset: the rows whose source or target equals a line of the held-out files the step's filters name."""
        from dataset_preprocessing.core.report import ReportSection, html_table

        title = "Rows that equal a held-out line"
        absent = [path for file_pair in file_pairs for path in file_pair if not os.path.isfile(self.heldout_path(path))]
        if absent:
            return ReportSection(title, html_table(["held-out file that is not on this machine"], [[self.heldout_path(path)] for path in absent]))
        heldout = self.read_heldout(file_pairs)
        source = np.isin(hashes["source", "exact"], heldout.source["exact"])
        target = np.isin(hashes["target", "exact"], heldout.target["exact"])
        either = {
            level: np.isin(hashes["source", level], heldout.source[level]) | np.isin(hashes["target", level], heldout.target[level])
            for level in TEXT_LEVELS
        }
        counted = {
            "source_exact": corpus.counts(source),
            "target_exact": corpus.counts(target),
            **{f"either_side_{level}": corpus.counts(mask) for level, mask in either.items()},
        }
        totals = {
            "source_exact": int(source.sum()),
            "target_exact": int(target.sum()),
            **{f"either_side_{level}": int(mask.sum()) for level, mask in either.items()},
        }
        headers = [
            "dataset", "rows", "source equals a held-out source line", "target equals a held-out target line",
            "either side, exact text", "either side, normalised text", "either side, loose text",
        ]
        per_dataset = corpus.counts()
        lines = [[name, per_dataset[name]] + [counted[key].get(name, 0) for key in counted] for name in per_dataset]
        lines.append(["all datasets", sum(per_dataset.values())] + [totals[key] for key in counted])
        files = html_table(["held-out file", "side", "lines"], [[one["file"], one["side"], one["lines"]] for one in heldout.files], text_columns=(0, 1))
        statistics = {"files": heldout.files, "rows": totals, "rows_per_dataset": counted}
        return ReportSection(title, files + html_table(headers, lines), statistics)


# ----------------------------------------------------------------------------------------------
# The report's numbers
# ----------------------------------------------------------------------------------------------


def comparison_name(comparison: Tuple[str, str]) -> str:
    """A comparison as the report writes it: ``pair, exact text``."""
    return f"{comparison[0]}, {comparison[1]} text"


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f} %" if whole else ""


def _summary_of(groups: Groups, corpus: "CorpusIndex") -> Dict[str, Any]:
    """The numbers of one comparison: its groups by size, and the rows that repeat an earlier row, in total and per dataset."""
    repeats = groups.beyond(1)
    band = np.searchsorted(np.asarray(SIZE_BAND_LAST_SIZES), groups.sizes, side="left")
    several = groups.sizes > 1
    return {
        "groups": int(groups.sizes.size),
        "groups_of_several_rows": int(several.sum()),
        "rows_in_groups_of_several_rows": int(groups.sizes[several].sum()),
        "rows_repeating_an_earlier_row": int(repeats.sum()),
        "largest_group": int(groups.sizes.max()),
        "groups_by_size": dict(zip(SIZE_BAND_NAMES, np.bincount(band, minlength=len(SIZE_BAND_NAMES)).tolist())),
        "rows_by_group_size": dict(zip(SIZE_BAND_NAMES, np.bincount(band, weights=groups.sizes, minlength=len(SIZE_BAND_NAMES)).astype(np.int64).tolist())),
        "rows_repeating_an_earlier_row_per_dataset": corpus.counts(repeats),
    }


def _shared_between_datasets(groups: Groups, corpus: "CorpusIndex") -> List[Dict[str, Any]]:
    """For every two datasets: how many different texts occur in both. For one dataset: how many occur in it more than once."""
    datasets = len(corpus.names)
    several = np.flatnonzero(groups.sizes > 1)
    if several.size == 0:
        return []
    in_several = np.repeat(groups.sizes > 1, groups.sizes)  # per entry of the order: its group has several rows
    renumbered = np.repeat(np.arange(several.size), groups.sizes[several])
    rows_per_dataset = np.bincount(
        renumbered * datasets + corpus.codes[groups.order[in_several]], minlength=several.size * datasets
    ).reshape(several.size, datasets)
    occurs = (rows_per_dataset > 0).astype(np.int64)
    in_both = occurs.T @ occurs
    more_than_once = (rows_per_dataset > 1).sum(axis=0)
    found = []
    for first in range(datasets):
        if more_than_once[first]:
            found.append({"dataset": corpus.names[first], "other_dataset": corpus.names[first], "texts": int(more_than_once[first])})
        for second in range(first + 1, datasets):
            if in_both[first, second]:
                found.append({"dataset": corpus.names[first], "other_dataset": corpus.names[second], "texts": int(in_both[first, second])})
    return sorted(found, key=lambda one: -one["texts"])


def _largest_groups(groups: Groups, exact_pair_hashes: np.ndarray, keys: np.ndarray, how_many: int) -> List[Dict[str, Any]]:
    """The largest groups: their size, how many different exact pairs they hold, and the first row of a few of those."""
    several = np.flatnonzero(groups.sizes > 1)
    chosen = several[np.argsort(-groups.sizes[several], kind="stable")[:how_many]]
    found = []
    for group in chosen.tolist():
        members = np.sort(groups.order[groups.starts[group]: groups.starts[group] + groups.sizes[group]])
        _, first_of_each = np.unique(exact_pair_hashes[members], return_index=True)
        examples = members[np.sort(first_of_each)[:EXAMPLE_ROWS_PER_GROUP]]
        found.append({
            "rows": int(groups.sizes[group]),
            "different_exact_pairs": int(first_of_each.size),
            "example_positions": examples,
        })
    return found


# ----------------------------------------------------------------------------------------------
# The report's sections
# ----------------------------------------------------------------------------------------------


def _comparisons_section(summaries: Dict[Tuple[str, str], Dict[str, Any]], rows: int) -> "ReportSection":
    from dataset_preprocessing.core.report import ReportSection, html_table

    headers = [
        "what is equal", "text compared", "groups of 2 or more rows", "rows in those groups",
        "rows that repeat an earlier row", "share of all rows", "rows in the largest group",
    ]
    lines = [
        [
            comparison[0], comparison[1], summary["groups_of_several_rows"], summary["rows_in_groups_of_several_rows"],
            summary["rows_repeating_an_earlier_row"], _share(summary["rows_repeating_an_earlier_row"], rows), summary["largest_group"],
        ]
        for comparison, summary in summaries.items()
    ]
    statistics = {
        "rows": rows,
        "comparisons": {
            hash_column(*comparison): {key: value for key, value in summary.items() if not isinstance(value, dict)}
            for comparison, summary in summaries.items()
        },
    }
    return ReportSection("Rows with equal text", html_table(headers, lines, text_columns=(0, 1)), statistics)


def _group_sizes_section(summaries: Dict[Tuple[str, str], Dict[str, Any]]) -> "ReportSection":
    from dataset_preprocessing.core.report import ReportSection, html_table

    shown = [comparison for comparison in COMPARISONS_SHOWN if comparison in summaries]
    parts, statistics = [], {}
    for key, what in (("groups_by_size", "groups"), ("rows_by_group_size", "rows")):
        headers = ["rows in a group"] + [f"{what}: {comparison_name(comparison)}" for comparison in shown]
        lines = [[band] + [summaries[comparison][key][band] for comparison in shown] for band in SIZE_BAND_NAMES]
        parts.append(html_table(headers, lines))
        statistics[key] = {hash_column(*comparison): summaries[comparison][key] for comparison in summaries}
    return ReportSection("Groups of rows with equal text, by their size", "".join(parts), statistics)


def _datasets_section(summaries: Dict[Tuple[str, str], Dict[str, Any]], corpus: "CorpusIndex") -> "ReportSection":
    from dataset_preprocessing.core.report import ReportSection, bar_figure, html_table

    shown = [comparison for comparison in COMPARISONS_SHOWN if comparison in summaries]
    per_dataset = corpus.counts()
    headers = ["dataset", "rows"]
    for comparison in shown:
        headers += [f"repeat an earlier row: {comparison_name(comparison)}", "share"]
    lines = []
    for name, rows in per_dataset.items():
        line: List[Any] = [name, rows]
        for comparison in shown:
            repeats = summaries[comparison]["rows_repeating_an_earlier_row_per_dataset"].get(name, 0)
            line += [repeats, _share(repeats, rows)]
        lines.append(line)
    statistics = {
        "rows_per_dataset": per_dataset,
        "rows_repeating_an_earlier_row": {
            hash_column(*comparison): summary["rows_repeating_an_earlier_row_per_dataset"] for comparison, summary in summaries.items()
        },
    }
    repeats = summaries["pair", "exact"]["rows_repeating_an_earlier_row_per_dataset"]
    figure = bar_figure(
        {name: rows - repeats.get(name, 0) for name, rows in per_dataset.items()},
        "Rows per dataset, by exact pair",
        second={name: repeats.get(name, 0) for name in per_dataset},
        labels=("first row of its pair", "repeats an earlier row"),
        category_label="dataset",
    )
    return ReportSection("Rows that repeat an earlier row, per dataset", html_table(headers, lines), statistics, {"deduplicate_per_dataset": figure})


def _shared_section(shared: List[Dict[str, Any]]) -> "ReportSection":
    from dataset_preprocessing.core.report import ReportSection, html_table

    headers = ["dataset", "other dataset (the same one: pairs that occur in it more than once)", "different exact pairs in both"]
    lines = [[one["dataset"], one["other_dataset"], one["texts"]] for one in shared]
    statistics = {"pairs": [{"dataset": one["dataset"], "other_dataset": one["other_dataset"], "different_exact_pairs": one["texts"]} for one in shared]}
    return ReportSection("Exact pairs that datasets share", html_table(headers, lines, text_columns=(0, 1)), statistics)


def _largest_groups_section(largest: List[Dict[str, Any]], context: "ReportContext", corpus: "CorpusIndex", keys: np.ndarray) -> "ReportSection":
    """The largest groups of loosely equal pairs, each with a few of its rows that differ as exact pairs. Holds rows of the data."""
    from dataset_preprocessing.core import rows as rows_module
    from dataset_preprocessing.core.report import ReportSection, html_table

    positions = np.concatenate([group["example_positions"] for group in largest])
    texts = context.text_of(keys[positions])
    file_id, line_number = rows_module.split_row_keys(keys)
    headers = ["group", "rows in the group", "different exact pairs in it", "dataset", "file", "line", "source", "target"]
    lines = []
    for number, group in enumerate(largest, start=1):
        for position in group["example_positions"].tolist():
            source, target = texts[int(keys[position])]
            lines.append([
                number, group["rows"], group["different_exact_pairs"], corpus.names[corpus.codes[position]],
                int(file_id[position]), int(line_number[position]), source, target,
            ])
    statistics = {"groups": [{"rows": group["rows"], "different_exact_pairs": group["different_exact_pairs"]} for group in largest]}
    return ReportSection(
        "The largest groups of pairs that are equal as loose text",
        html_table(headers, lines, text_columns=(3,), sentence_columns=(6, 7)),
        statistics,
    )
