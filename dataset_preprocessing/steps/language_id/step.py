"""The language of each side, by a model and by its characters (features/17_dataset_preprocessing,
plan §4; evidence 3.3 and A2 to A4).

Per side the step stores the label GlotLID gives the line and its probability, and how many kana
and Han characters the line has. For the target it also stores how many characters exist only in
Traditional Chinese and how many only in Simplified Chinese, and the script those two counts say.
GlotLID has one label for Mandarin in either script, so the script is decided by characters, with
OpenCC's character tables (``opencc/``).

The filters are the default ones (conditions on columns) plus one setting, ``include_traditional``:
unless it is true, rows whose target is Traditional are dropped. It is applied as a condition on
``target_script``, so the report page shows it with the others.

GlotLID is a fastText model and runs on CPU, in the shared CPU environment. The model file is
downloaded once, into ``<work_dir>/models/``, by the first task that needs it. See README.md.
"""

from __future__ import annotations

import os
import re
import time
import urllib.request
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from dataset_preprocessing.core.atomic import atomic_write
from dataset_preprocessing.core.config import Condition, FilterConfig
from dataset_preprocessing.core.step import Column, ShardRows, Step, StepError

if TYPE_CHECKING:
    from dataset_preprocessing.core.report import ReportContext, ReportSection

# The model: a file of a Hugging Face repository at a fixed revision. model_v4.bin is the file that
# the repository's model.bin was on 2026-12-15 (GlotLID v4, 2060 labels), under a name that stays.
STEP_SETTINGS = {
    "model": "cis-lmu/glotlid",
    "model_file": "model_v4.bin",
    "model_revision": "4f3ae7047429cd39a273cd98a64e96b26a3402d7",
}
FILTER_SETTINGS = {"include_traditional": False}  # true keeps the rows whose target is Traditional Chinese
FINGERPRINT_SETTINGS = ["model", "model_file", "model_revision"]

SIDES = ("source", "target")
LABEL_PREFIX = "__label__"  # fastText writes a label as __label__jpn_Jpan
NO_LABEL = "no_label"  # a side without text, or one the model gives no label
JAPANESE, MANDARIN = "jpn_Jpan", "cmn_Hani"  # the labels of the two languages of this pipeline
TRADITIONAL, SIMPLIFIED, UNDETERMINED = "traditional", "simplified", "undetermined"
NOT_A_NUMBER = float("nan")

# Kana letters: hiragana (U+3041 to U+3096), katakana (U+30A1 to U+30FA), the small katakana for
# Ainu (U+31F0 to U+31FF) and half-width katakana (U+FF66 to U+FF9D without the mark U+FF70). The
# middle dot (U+30FB) and the long-vowel mark (U+30FC) are in the katakana block but are not
# letters, and both occur in Chinese text, so they do not count.
_KANA = re.compile("[\u3041-\u3096\u30a1-\u30fa\u31f0-\u31ff\uff66-\uff6f\uff71-\uff9d]")
# Han characters: the unified ideographs and their extensions, the compatibility ideographs, and
# the iteration mark (U+3005) and the zero (U+3007), which Unicode counts as Han.
_HAN = re.compile(
    "[\u3005\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0002a6df\U0002a700-\U0002ebef\U0002f800-\U0002fa1f\U00030000-\U000323af]"
)

OPENCC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opencc")
MODEL_URL = "https://huggingface.co/{model}/resolve/{model_revision}/{model_file}"
DOWNLOAD_MARK = ".downloading"  # next to the model file while one process downloads it
DOWNLOAD_ABANDONED_SECONDS = 300  # a download whose mark was not touched for this long is taken over
DOWNLOAD_PAUSE_SECONDS = 5
DOWNLOAD_BLOCK = 8 * 1024 * 1024


# ----------------------------------------------------------------------------------------------
# Characters
# ----------------------------------------------------------------------------------------------


def kana_characters(text: str) -> int:
    """How many kana letters (hiragana or katakana) a line has."""
    return len(_KANA.findall(text))


def han_characters(text: str) -> int:
    """How many Han characters a line has."""
    return len(_HAN.findall(text))


def read_character_table(path: str) -> Dict[str, List[str]]:
    """An OpenCC character table: per character, the characters it is converted to (the first is the usual one)."""
    table: Dict[str, List[str]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            character, _, converted = line.partition("\t")
            table[character] = converted.split(" ")
    return table


def script_only_characters(opencc_dir: str = OPENCC_DIR) -> Tuple[Set[str], Set[str]]:
    """The characters that exist only in Traditional Chinese, and those only in Simplified Chinese.

    A character is Traditional-only when OpenCC's Traditional-to-Simplified table converts it and
    never to itself, and Simplified-only the same way with the other table. A character that keeps
    its form in some uses (乾, 后) is in neither set, and neither is one that both tables convert.
    """
    traditional = {
        character for character, converted in read_character_table(os.path.join(opencc_dir, "TSCharacters.txt")).items() if character not in converted
    }
    simplified = {
        character for character, converted in read_character_table(os.path.join(opencc_dir, "STCharacters.txt")).items() if character not in converted
    }
    in_both = traditional & simplified
    return traditional - in_both, simplified - in_both


def _matching(characters: Set[str]) -> "re.Pattern[str]":
    return re.compile("[" + "".join(re.escape(character) for character in sorted(characters)) + "]")


TRADITIONAL_ONLY, SIMPLIFIED_ONLY = script_only_characters()
_TRADITIONAL_ONLY, _SIMPLIFIED_ONLY = _matching(TRADITIONAL_ONLY), _matching(SIMPLIFIED_ONLY)


def traditional_only_characters(text: str) -> int:
    """How many characters of a line exist only in Traditional Chinese."""
    return len(_TRADITIONAL_ONLY.findall(text))


def simplified_only_characters(text: str) -> int:
    """How many characters of a line exist only in Simplified Chinese."""
    return len(_SIMPLIFIED_ONLY.findall(text))


def script_of(traditional_only: int, simplified_only: int) -> str:
    """The script two counts say: the one with more characters of its own; ``undetermined`` when they are equal.

    Comparing the counts keeps a Simplified line that quotes one Traditional character. A line of
    characters that both scripts share has 0 and 0.
    """
    if traditional_only > simplified_only:
        return TRADITIONAL
    return SIMPLIFIED if simplified_only > traditional_only else UNDETERMINED


# ----------------------------------------------------------------------------------------------
# The model file
# ----------------------------------------------------------------------------------------------


def download(url: str, path: str, heartbeat: Optional[str] = None) -> None:
    """Download a file to ``path`` (written under a temporary name first). ``heartbeat``: a file touched while it goes."""

    def write(temporary_path: str) -> None:
        with urllib.request.urlopen(url, timeout=120) as response, open(temporary_path, "wb") as handle:
            expected = response.headers.get("Content-Length")
            received = 0
            while True:
                block = response.read(DOWNLOAD_BLOCK)
                if not block:
                    break
                handle.write(block)
                received += len(block)
                if heartbeat is not None:
                    os.utime(heartbeat)
        if expected is not None and received != int(expected):
            raise OSError(f"received {received:,} of {int(expected):,} bytes")

    atomic_write(path, write)


def ensure_file(url: str, path: str, pause_seconds: float = DOWNLOAD_PAUSE_SECONDS, abandoned_seconds: float = DOWNLOAD_ABANDONED_SECONDS) -> str:
    """Make sure the file at ``path`` exists, downloading it from ``url`` when it does not.

    Tasks that start together would each download it. The first one to create the mark next to the
    file downloads; the others wait for the file. A mark that was not touched for
    ``abandoned_seconds`` belongs to a task that was killed, and is taken over.
    """
    mark = path + DOWNLOAD_MARK
    os.makedirs(os.path.dirname(path), exist_ok=True)
    while not os.path.isfile(path):
        try:
            os.close(os.open(mark, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(mark) > abandoned_seconds:
                    os.remove(mark)
                    continue
            except OSError:
                continue  # the mark went away between the two calls
            time.sleep(pause_seconds)
            continue
        try:
            if not os.path.isfile(path):  # nobody finished it while this task took the mark
                download(url, path, heartbeat=mark)
        except (OSError, ValueError) as error:
            raise StepError(
                f"Could not download {url}: {error}. Where there is a network, download it by hand to {path} "
                f"(curl -L -o '{path}' '{url}') and launch the step again."
            ) from error
        finally:
            if os.path.exists(mark):
                os.remove(mark)
    return path


def labels_of(model: Any, texts: Sequence[str]) -> Tuple[List[str], List[float]]:
    """The model's first label for every text and its probability. A text the model gives no label gets ``NO_LABEL``."""
    if not texts:
        return [], []
    predicted_labels, predicted_probabilities = model.predict(list(texts), k=1)
    labels, probabilities = [], []
    for of_text, probability_of_text in zip(predicted_labels, predicted_probabilities):
        if len(of_text):
            label = str(of_text[0])
            labels.append(label[len(LABEL_PREFIX):] if label.startswith(LABEL_PREFIX) else label)
            probabilities.append(min(float(probability_of_text[0]), 1.0))  # fastText can give 1.00001
        else:
            labels.append(NO_LABEL)
            probabilities.append(NOT_A_NUMBER)
    return labels, probabilities


# ----------------------------------------------------------------------------------------------
# The step
# ----------------------------------------------------------------------------------------------


def _columns() -> Dict[str, Column]:
    columns: Dict[str, Column] = {}
    for side in SIDES:
        columns[f"{side}_label"] = Column("str", f"the language and script GlotLID gives the {side} ({NO_LABEL}: a side without text)")
        columns[f"{side}_label_probability"] = Column("float32", f"the probability GlotLID gives the {side}'s label; no value for a side without text")
        columns[f"{side}_kana_characters"] = Column("int32", f"kana letters (hiragana and katakana) in the {side}")
        columns[f"{side}_han_characters"] = Column("int32", f"Han characters in the {side}")
    columns["target_traditional_only_characters"] = Column("int32", "characters of the target that exist only in Traditional Chinese")
    columns["target_simplified_only_characters"] = Column("int32", "characters of the target that exist only in Simplified Chinese")
    columns["target_script"] = Column(
        "str", "the script of the target: the one with more characters of its own; undetermined when the two counts are equal"
    )
    return columns


class LanguageIdStep(Step):
    """GlotLID's label and probability, kana and Han counts per side; the script of the target by its characters."""

    columns = _columns()
    _model: Any = None  # loaded once per process, at the first compute call; a test puts a made-up one here

    # -- the model -------------------------------------------------------------------------------

    def model_url(self) -> str:
        return MODEL_URL.format(**{name: self.settings[name] for name in STEP_SETTINGS})

    def model_path(self) -> str:
        """Where the model file is kept: under the work folder's parent, so the sample and the full pipeline share it."""
        return os.path.join(
            self.pipeline.work_dir, "models", str(self.settings["model"]).replace("/", "--"), str(self.settings["model_revision"]),
            str(self.settings["model_file"]),
        )

    def model(self) -> Any:
        """The fastText model, loaded once per process. The file is downloaded first when it is not there yet."""
        if self._model is None:
            import fasttext  # in the CPU environment: fasttext-turbo, which GlotLID's model card recommends

            self._model = fasttext.load_model(ensure_file(self.model_url(), self.model_path()))
        return self._model

    # -- pass 1 ----------------------------------------------------------------------------------

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        values: Dict[str, Sequence] = {}
        for side, lines in zip(SIDES, (rows.source, rows.target)):
            with_text = [position for position, line in enumerate(lines) if line.strip()]
            found_labels, found_probabilities = labels_of(self.model(), [lines[position] for position in with_text])
            labels, probabilities = [NO_LABEL] * len(lines), [NOT_A_NUMBER] * len(lines)
            for position, label, probability in zip(with_text, found_labels, found_probabilities):
                labels[position], probabilities[position] = label, probability
            values[f"{side}_label"] = labels
            values[f"{side}_label_probability"] = probabilities
            values[f"{side}_kana_characters"] = [kana_characters(line) for line in lines]
            values[f"{side}_han_characters"] = [han_characters(line) for line in lines]
        traditional = [traditional_only_characters(line) for line in rows.target]
        simplified = [simplified_only_characters(line) for line in rows.target]
        values["target_traditional_only_characters"] = traditional
        values["target_simplified_only_characters"] = simplified
        values["target_script"] = [script_of(one, other) for one, other in zip(traditional, simplified)]
        return values

    # -- pass 2 ----------------------------------------------------------------------------------

    def filter_conditions(self, filter_config: FilterConfig) -> Sequence[Condition]:
        """The filter's conditions; unless ``include_traditional`` is true, also: the target is not Traditional."""
        conditions = list(filter_config.conditions)
        if not filter_config.settings["include_traditional"]:
            conditions.append(Condition("target_script", "in", [SIMPLIFIED, UNDETERMINED]))
        return conditions

    # -- report ----------------------------------------------------------------------------------

    def report_sections(self, context: "ReportContext") -> List["ReportSection"]:
        """What the page's controls cannot show: labels and scripts per dataset, where the label and the
        characters disagree, and the label and its probability by line length."""
        from dataset_preprocessing.core.report import CorpusIndex

        table = context.table
        rows = table.present[self.column_name("source_label")]
        if not rows.any():
            return []
        corpus = CorpusIndex.of_table(table).select(rows)
        columns: Dict[str, Any] = {
            name: table.columns[self.column_name(name)][rows] for name, column in self.columns.items() if column.dtype != "str"
        }
        for name, column in self.columns.items():
            if column.dtype == "str":  # compared as small numbers: 27 million strings would take gigabytes as numpy text
                columns[name] = LabelCodes.of(table.columns[self.column_name(name)][rows])
        return [
            _labels_section(columns, corpus),
            _script_section(columns, corpus),
            _disagreement_section(columns, corpus),
            *_by_length_sections(context, rows, columns),
        ]


# ----------------------------------------------------------------------------------------------
# Report sections
# ----------------------------------------------------------------------------------------------

LABELS_PER_DATASET = 3  # the most frequent labels of a side that the table names per dataset
ALL_DATASETS = "all datasets"


class LabelCodes:
    """A label column as small numbers: every row holds the position of its label in ``labels``."""

    def __init__(self, labels: List[str], codes: np.ndarray) -> None:
        self.labels, self.codes = labels, codes

    @staticmethod
    def of(values: np.ndarray) -> "LabelCodes":
        import pyarrow as pa

        encoded = pa.array(values, type=pa.string(), from_pandas=True).dictionary_encode()
        return LabelCodes([str(label) for label in encoded.dictionary.to_pylist()], encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64))

    def equals(self, label: str) -> np.ndarray:
        """For every row: whether it has this label."""
        return self.codes == self.labels.index(label) if label in self.labels else np.zeros(self.codes.size, dtype=bool)


def _share(count: int, rows: int) -> str:
    return f"{100 * count / rows:.1f} %" if rows else ""


def _per_dataset(corpus: Any, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Rows per dataset, with the total in front; with ``mask``, the rows where it is true."""
    counted = np.bincount(corpus.codes if mask is None else corpus.codes[mask], minlength=len(corpus.names))
    return np.concatenate(([counted.sum()], counted))


def _labels_section(columns: Dict[str, Any], corpus: Any) -> "ReportSection":
    """Per side and dataset: the most frequent labels and their share of the dataset's rows."""
    from dataset_preprocessing.core.report import ReportSection, html_table

    names = [ALL_DATASETS] + corpus.names
    parts, statistics = [], {}
    for side in SIDES:
        labels, codes = columns[f"{side}_label"].labels, columns[f"{side}_label"].codes
        per_dataset = np.bincount(corpus.codes * len(labels) + codes, minlength=len(corpus.names) * len(labels)).reshape(len(corpus.names), len(labels))
        counted = np.vstack((per_dataset.sum(axis=0), per_dataset))
        headers = ["dataset", "rows"]
        for rank in ("most frequent label", "second", "third")[:LABELS_PER_DATASET]:
            headers += [rank, "share"]
        lines, of_side = [], {}
        for name, counts in zip(names, counted):
            rows_of = int(counts.sum())
            if not rows_of:
                continue
            order = np.lexsort((np.array(labels, dtype=str), -counts))[:LABELS_PER_DATASET]
            top = [(labels[index], int(counts[index])) for index in order if counts[index]]
            of_side[name] = {"rows": rows_of, "labels": dict(top)}
            line: List[Any] = [name, rows_of]
            for label, count in top:
                line += [label, _share(count, rows_of)]
            lines.append(line + [""] * (len(headers) - len(line)))
        statistics[side] = of_side
        text_columns = tuple(range(0, len(headers), 2)) + tuple(range(3, len(headers), 2))
        parts.append(f"<h4>{side.capitalize()}</h4>\n" + html_table(headers, lines, text_columns=text_columns))
    return ReportSection("Labels per dataset", "\n".join(parts), statistics)


def _script_section(columns: Dict[str, Any], corpus: Any) -> "ReportSection":
    """Per dataset: the script of the target, the sources without kana and the targets with kana."""
    from dataset_preprocessing.core.report import ReportSection, bar_figure, html_table

    script = columns["target_script"]
    groups = {
        "target_traditional": script.equals(TRADITIONAL),
        "target_simplified": script.equals(SIMPLIFIED),
        "target_undetermined": script.equals(UNDETERMINED),
        "source_without_kana": columns["source_kana_characters"] == 0,
        "target_with_kana": columns["target_kana_characters"] > 0,
    }
    rows = _per_dataset(corpus)
    counted = {group: _per_dataset(corpus, mask) for group, mask in groups.items()}
    headers = [
        "dataset", "rows", "target Traditional", "share", "target Simplified", "target undetermined",
        "source without kana", "share", "target with kana", "share",
    ]
    lines, statistics = [], {}
    for position, name in enumerate([ALL_DATASETS] + corpus.names):
        rows_of = int(rows[position])
        if not rows_of:
            continue
        of_dataset = {group: int(counts[position]) for group, counts in counted.items()}
        statistics[name] = {"rows": rows_of, **of_dataset}
        lines.append([
            name, rows_of, of_dataset["target_traditional"], _share(of_dataset["target_traditional"], rows_of),
            of_dataset["target_simplified"], of_dataset["target_undetermined"],
            of_dataset["source_without_kana"], _share(of_dataset["source_without_kana"], rows_of),
            of_dataset["target_with_kana"], _share(of_dataset["target_with_kana"], rows_of),
        ])
    traditional = {name: one["target_traditional"] for name, one in statistics.items() if name != ALL_DATASETS}
    figure = bar_figure(traditional, "Rows whose target is Traditional Chinese, per dataset", category_label="dataset")
    return ReportSection(
        "Script of the target, and kana, per dataset", html_table(headers, lines, text_columns=(0, 3, 7, 9)), statistics,
        {"language_id_target_script_per_dataset": figure},
    )


def _disagreement_section(columns: Dict[str, Any], corpus: Any) -> "ReportSection":
    """Per dataset: the rows where the model's label and the characters of the line say different things."""
    from dataset_preprocessing.core.report import ReportSection, html_table

    source_japanese, target_mandarin = columns["source_label"].equals(JAPANESE), columns["target_label"].equals(MANDARIN)
    source_kana, target_kana = columns["source_kana_characters"], columns["target_kana_characters"]
    groups = {
        f"source labelled {JAPANESE}, without kana": source_japanese & (source_kana == 0),
        f"source with kana, not labelled {JAPANESE}": ~source_japanese & (source_kana > 0),
        f"target labelled {MANDARIN}, with kana": target_mandarin & (target_kana > 0),
        f"target of Han characters without kana, not labelled {MANDARIN}":
            ~target_mandarin & (target_kana == 0) & (columns["target_han_characters"] > 0),
    }
    rows = _per_dataset(corpus)
    counted = {group: _per_dataset(corpus, mask) for group, mask in groups.items()}
    lines, statistics = [], {}
    for position, name in enumerate([ALL_DATASETS] + corpus.names):
        if not rows[position]:
            continue
        of_dataset = {group: int(counts[position]) for group, counts in counted.items()}
        statistics[name] = {"rows": int(rows[position]), **of_dataset}
        lines.append([name, int(rows[position])] + list(of_dataset.values()))
    return ReportSection("Label against characters: rows where they disagree", html_table(["dataset", "rows"] + list(groups), lines), statistics)


def _by_length_sections(context: "ReportContext", rows: np.ndarray, columns: Dict[str, Any]) -> List["ReportSection"]:
    """Per length band of each side: how many of its lines get the expected label, and the label's probability.

    ``rows``: the rows of the report's table that have the step's values; ``columns`` hold those rows.
    Needs the lengths of ``length_statistics`` for the rows; without them a note says so.
    """
    from dataset_preprocessing.core import report_lengths
    from dataset_preprocessing.core.report import ReportSection, html_table

    title = "Label and its probability by line length"
    lengths = report_lengths.lengths_of(context)
    if lengths is None:
        return [report_lengths.no_lengths_section(context, title)]
    edges = context.pipeline.report.length_bands
    has_lengths = lengths.present[rows]
    parts, statistics, figures = [], {}, {}
    for side, expected in zip(SIDES, (JAPANESE, MANDARIN)):
        probability = columns[f"{side}_label_probability"]
        used = has_lengths & ~np.isnan(probability)  # the lines with a label
        if not used.any():
            continue
        characters = lengths.characters[side][rows]
        of_side = report_lengths.band_statistics(probability[used], characters[used], edges)
        with_expected = used & columns[f"{side}_label"].equals(expected)
        expected_per_band = np.bincount(report_lengths.band_of(characters[with_expected], edges), minlength=len(of_side))
        for band, count in zip(of_side, expected_per_band):
            band["expected_label"] = int(count)
        statistics[side] = of_side
        headers = [
            f"{side} characters", "rows", "share of rows", f"labelled {expected}", "share of the band",
            "probability: mean", "probability: 10 %", "probability: median", "probability: 90 %",
        ]
        lines = [
            [band["band"], band["rows"], report_lengths.percent(band["share"]), band["expected_label"],
             report_lengths.percent(band["expected_label"] / band["rows"] if band["rows"] else None),
             band["mean"], band["low"], band["median"], band["high"]]
            for band in of_side
        ]
        parts.append(f"<h4>{side.capitalize()}</h4>\n" + html_table(headers, lines, text_columns=(0, 2, 4)))
        name = f"{context.step.name}.{side}_label_probability"
        figures[f"{name}_by_{side}_length"] = report_lengths.band_figure(
            of_side, f"{name} by {side} length", f"{side} length in characters", f"probability of the {side}'s label"
        )
    if not parts:
        return [report_lengths.no_lengths_section(context, title)]
    return [ReportSection(title, "\n".join(parts), statistics, figures)]
