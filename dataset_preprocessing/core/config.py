"""Pipeline configuration: plain YAML read into dataclasses.

No Hydra or OmegaConf, so the core can be imported in every step's environment. Everything is
checked when the file is loaded, so a mistake fails before anything is submitted: an unknown key, a
missing environment variable, a duplicate step name or file id, a step type without a directory, or
an input that names no step filter.

Step-specific keys are declared by the step itself, as module-level constants in
``steps/<type>/step.py``:

    STEP_SETTINGS = {"model": REQUIRED, "batch_size": 64}    # keys allowed in the step entry
    FILTER_SETTINGS = {"include_traditional": False}         # keys allowed in each of its filters
    FINGERPRINT_SETTINGS = ["model", "precision"]            # step settings that change the values

A value is ``REQUIRED`` or the default; the default's type is the type a yaml value must have.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import yaml

from dataset_preprocessing.core.atomic import atomic_write_text

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_STEPS_DIR = os.path.join(PACKAGE_DIR, "steps")
TESTING_STEPS_DIR = os.path.join(PACKAGE_DIR, "core", "testing_steps")  # the made-up step types of the tests

REQUIRED = "<required>"  # the value of a step setting that has no default

ALL_ROWS = "all"  # the row list that holds every ingested row
SUBSET_PREFIX = "subsets/"

PIPELINE_YAML_NAME = "pipeline.yaml"  # in the work folder: the resolved config as launched
GIT_REVISION_NAME = "git_rev"  # in the work folder: the commit of the code that was launched

CONDITION_OPERATORS = (
    "equals",
    "in",
    "at_least",
    "at_most",
    "drop_top_fraction",
    "drop_bottom_fraction",
    "keep_top_rows",
    "keep_bottom_rows",
)
MISSING_POLICIES = ("stop", "drop")

_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class PipelineError(Exception):
    """A problem the user can act on. Every error class of the pipeline derives from it; a command prints it in one line."""


class ConfigError(PipelineError):
    """A pipeline yaml that cannot be used. The message says which key and why."""


# ----------------------------------------------------------------------------------------------
# The schema
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusFile:
    """One line-aligned raw file pair. ``file_id`` is the first half of every row id of the file."""

    file_id: int
    corpus: str
    source: str
    target: str


@dataclass(frozen=True)
class SampleConfig:
    """The small random sample that ``SAMPLE=1`` ingests in place of the full data."""

    fraction: float
    minimum_rows_per_corpus: int
    seed: int
    shard_size: int


@dataclass(frozen=True)
class ReportConfig:
    """Settings shared by every report."""

    length_bands: Tuple[int, ...]  # band edges in characters, for the quality steps' reports


@dataclass(frozen=True)
class SlurmConfig:
    """Resources of one Slurm job (one array task of a step, or a single job)."""

    partition: str
    time: str
    mem_gb: int
    cpus: int
    gres: Optional[str] = None


@dataclass(frozen=True)
class Condition:
    """One condition of the default filter: ``{column: <name>, <operator>: <value>}``."""

    column: str
    operator: str
    value: Any


@dataclass(frozen=True)
class FilterConfig:
    """A named filter of a step: which rows it reads and which of them it keeps."""

    name: str
    input: Tuple[str, ...]
    conditions: Tuple[Condition, ...]
    missing: str
    settings: Mapping[str, Any]


@dataclass(frozen=True)
class StepConfig:
    """One entry of ``steps:``. ``type`` names the step directory; ``name`` names its output."""

    name: str
    type: str
    input: Tuple[str, ...]
    slurm: SlurmConfig
    array_tasks: int
    settings: Mapping[str, Any]
    filters: Mapping[str, FilterConfig]
    fingerprint: str
    has_own_environment: bool

    @property
    def environment(self) -> str:
        """The environment the step runs in: its own, or the shared CPU one."""
        return self.type if self.has_own_environment else "cpu"


@dataclass(frozen=True)
class PipelineConfig:
    """A whole pipeline yaml, checked and with environment variables expanded."""

    name: str
    raw_dir: str
    work_dir: str
    source_language: str
    target_language: str
    shard_size: int
    files: Tuple[CorpusFile, ...]
    ignore: Tuple[str, ...]
    sample: Optional[SampleConfig]
    sample_active: bool
    report: ReportConfig
    single_job_slurm: SlurmConfig
    steps: Tuple[StepConfig, ...]
    heldout_dir: Optional[str] = None
    path: Optional[str] = field(default=None, compare=False)

    @property
    def work_folder(self) -> str:
        """Where everything this pipeline writes goes: ``<work_dir>/<pipeline name>``."""
        return os.path.join(self.work_dir, self.name)

    def step(self, name: str) -> StepConfig:
        """The step called ``name``."""
        for step in self.steps:
            if step.name == name:
                return step
        known = ", ".join(step.name for step in self.steps) or "none"
        raise ConfigError(f"No step named '{name}' in pipeline '{self.name}'. Steps: {known}.")

    def filter(self, step_name: str, filter_name: str) -> FilterConfig:
        """The filter ``filter_name`` of step ``step_name``."""
        step = self.step(step_name)
        if filter_name not in step.filters:
            known = ", ".join(step.filters) or "none"
            raise ConfigError(f"Step '{step_name}' has no filter '{filter_name}'. Filters: {known}.")
        return step.filters[filter_name]


# ----------------------------------------------------------------------------------------------
# Small checks
# ----------------------------------------------------------------------------------------------


def _expand_environment(value: Any, where: str) -> Any:
    """Replace ``${env:NAME}`` in every string of a yaml value. A missing variable is an error."""
    if isinstance(value, str):

        def substitute(match: "re.Match[str]") -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ConfigError(
                    f"{where}: the environment variable {name} is not set "
                    "(dataset_preprocessing/local_setting.sh sets the HFMT_PREPROCESS_* variables)."
                )
            return os.environ[name]

        return _ENV_PATTERN.sub(substitute, value)
    if isinstance(value, list):
        return [_expand_environment(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        return {key: _expand_environment(item, f"{where}.{key}") for key, item in value.items()}
    return value


def _mapping(value: Any, where: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}.")
    for key in value:
        if not isinstance(key, str):
            raise ConfigError(f"{where}: keys must be strings, got {key!r}.")
    return value


def _check_keys(value: Dict[str, Any], where: str, required: Tuple[str, ...], optional: Tuple[str, ...] = ()) -> None:
    """Fail on a key that is not known and on a required key that is absent."""
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        allowed = ", ".join(required + optional)
        raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}. Allowed: {allowed}.")
    absent = [key for key in required if key not in value]
    if absent:
        raise ConfigError(f"{where}: missing key(s) {', '.join(absent)}.")


def _typed(value: Any, expected: type, where: str) -> Any:
    """Return ``value`` if it has the expected yaml type. A bool is never accepted as a number."""
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    is_bool_for_number = isinstance(value, bool) and expected in (int, float)
    if not isinstance(value, expected) or is_bool_for_number:
        raise ConfigError(f"{where}: expected {expected.__name__}, got {value!r}.")
    return value


def _name(value: Any, where: str) -> str:
    """A name used in file paths: letters, digits, ``_``, ``-`` and ``.`` only."""
    _typed(value, str, where)
    if not _NAME_PATTERN.match(value):
        raise ConfigError(f"{where}: '{value}' is not a usable name (letters, digits, '_', '-', '.').")
    return value


def _identifier(value: Any, where: str) -> str:
    """The name of a step, a step type or a filter: no dot, since a column is written ``<step>.<column>``."""
    _typed(value, str, where)
    if not _IDENTIFIER_PATTERN.match(value):
        raise ConfigError(f"{where}: '{value}' is not a usable name (letters, digits, '_' and '-').")
    return value


def _positive(value: Any, where: str) -> int:
    _typed(value, int, where)
    if value < 1:
        raise ConfigError(f"{where}: must be at least 1, got {value}.")
    return value


def _row_list_names(value: Any, where: str) -> Tuple[str, ...]:
    """An ``input:`` value: one row-list name or a list of them (the rows in every one)."""
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ConfigError(f"{where}: expected a row-list name or a non-empty list of names, got {value!r}.")
    return tuple(names)


# ----------------------------------------------------------------------------------------------
# What a step declares about itself
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StepDeclaration:
    """The step-specific keys a step type allows, read from its ``step.py`` without importing it."""

    step_settings: Mapping[str, Any]
    filter_settings: Mapping[str, Any]
    fingerprint_settings: Tuple[str, ...]
    has_own_environment: bool


def step_folder(step_type: str, steps_dir: str = DEFAULT_STEPS_DIR) -> str:
    """The folder of a step type: ``<steps_dir>/<type>``, or ``core/testing_steps/<type>`` for a made-up step of the tests."""
    folder = os.path.join(steps_dir, step_type)
    testing_folder = os.path.join(TESTING_STEPS_DIR, step_type)
    return testing_folder if os.path.isdir(testing_folder) and not os.path.isdir(folder) else folder


def read_step_declaration(step_type: str, steps_dir: str = DEFAULT_STEPS_DIR) -> StepDeclaration:
    """Read ``STEP_SETTINGS``, ``FILTER_SETTINGS`` and ``FINGERPRINT_SETTINGS`` of a step type.

    The constants are read from the source text, not by importing the module, so a config can be
    checked in any environment (the launcher runs where the step's own libraries are not installed).
    They must therefore be literals; ``REQUIRED`` is the one name allowed in them.
    """
    folder = step_folder(step_type, steps_dir)
    step_file = os.path.join(folder, "step.py")
    if not os.path.isfile(step_file):
        raise ConfigError(f"Step type '{step_type}': there is no {step_file}.")
    with open(step_file, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=step_file)
    wanted = {"STEP_SETTINGS": {}, "FILTER_SETTINGS": {}, "FINGERPRINT_SETTINGS": []}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            wanted[target.id] = _literal(node.value, f"{step_file}: {target.id}")
    step_settings, filter_settings = wanted["STEP_SETTINGS"], wanted["FILTER_SETTINGS"]
    fingerprint_settings = tuple(wanted["FINGERPRINT_SETTINGS"])
    if not isinstance(step_settings, dict) or not isinstance(filter_settings, dict):
        raise ConfigError(f"{step_file}: STEP_SETTINGS and FILTER_SETTINGS must be dictionaries.")
    for key in fingerprint_settings:
        if key not in step_settings:
            raise ConfigError(f"{step_file}: FINGERPRINT_SETTINGS names '{key}', which is not in STEP_SETTINGS.")
    reserved = set(_STEP_REQUIRED + _STEP_OPTIONAL) & set(step_settings) | set(_FILTER_REQUIRED + _FILTER_OPTIONAL) & set(filter_settings)
    if reserved:
        raise ConfigError(f"{step_file}: {', '.join(sorted(reserved))} is a key of every step or filter already.")
    return StepDeclaration(
        step_settings=step_settings,
        filter_settings=filter_settings,
        fingerprint_settings=fingerprint_settings,
        has_own_environment=os.path.isfile(os.path.join(folder, "environment.yaml")),
    )


def _literal(node: ast.AST, where: str) -> Any:
    """Evaluate a literal in which the bare name ``REQUIRED`` stands for the ``REQUIRED`` marker."""

    class ReplaceRequired(ast.NodeTransformer):
        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            if name_node.id == "REQUIRED":
                return ast.copy_location(ast.Constant(REQUIRED), name_node)
            return name_node

    try:
        return ast.literal_eval(ReplaceRequired().visit(node))
    except (ValueError, SyntaxError) as error:
        raise ConfigError(f"{where} must be a literal (REQUIRED is the only name allowed): {error}") from error


def _settings(given: Dict[str, Any], declared: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """Step-specific values of a step or filter entry: the declared defaults, overridden by the yaml."""
    values: Dict[str, Any] = {}
    for key, default in declared.items():
        if key in given:
            value = given[key]
            if default is not None and default != REQUIRED:
                value = _typed(value, type(default), f"{where}.{key}")
            values[key] = value
        elif default == REQUIRED:
            raise ConfigError(f"{where}: missing key '{key}'.")
        else:
            values[key] = default
    return values


def step_fingerprint(step_type: str, settings: Mapping[str, Any], fingerprint_settings: Tuple[str, ...]) -> str:
    """A hash of what produces a step's values: its type and the settings it names.

    Batch size, the input rows and Slurm settings are not part of it: changing them changes no value.
    """
    content = {"type": step_type, "settings": {key: settings[key] for key in sorted(fingerprint_settings)}}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------
# Reading a pipeline yaml
# ----------------------------------------------------------------------------------------------

_TOP_REQUIRED = (
    "name",
    "raw_dir",
    "work_dir",
    "source_language",
    "target_language",
    "shard_size",
    "files",
    "report",
    "single_job_slurm",
    "steps",
)
_TOP_OPTIONAL = ("ignore", "sample", "heldout_dir")
_STEP_REQUIRED, _STEP_OPTIONAL = ("name", "type", "input", "slurm"), ("array_tasks", "filters")
_FILTER_REQUIRED, _FILTER_OPTIONAL = ("input",), ("keep", "missing")


def _corpus_files(raw: Any) -> Tuple[CorpusFile, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("files: expected a non-empty list of file pairs.")
    files = []
    for index, entry in enumerate(raw):
        where = f"files[{index}]"
        entry = _mapping(entry, where)
        _check_keys(entry, where, ("file_id", "corpus", "source", "target"))
        file_id = _typed(entry["file_id"], int, f"{where}.file_id")
        if not 0 <= file_id < 2**31:
            raise ConfigError(f"{where}.file_id: must be between 0 and 2^31 - 1, got {file_id}.")
        files.append(
            CorpusFile(
                file_id=file_id,
                corpus=_name(entry["corpus"], f"{where}.corpus"),
                source=_typed(entry["source"], str, f"{where}.source"),
                target=_typed(entry["target"], str, f"{where}.target"),
            )
        )
    for attribute in ("file_id", "corpus"):
        values = [getattr(corpus_file, attribute) for corpus_file in files]
        repeated = sorted({value for value in values if values.count(value) > 1})
        if repeated:
            raise ConfigError(f"files: duplicate {attribute} {', '.join(str(value) for value in repeated)}.")
    return tuple(files)


def _sample(raw: Any) -> SampleConfig:
    raw = _mapping(raw, "sample")
    _check_keys(raw, "sample", ("fraction", "minimum_rows_per_corpus", "seed", "shard_size"))
    fraction = _typed(raw["fraction"], float, "sample.fraction")
    if not 0 < fraction <= 1:
        raise ConfigError(f"sample.fraction: must be above 0 and at most 1, got {fraction}.")
    minimum_rows = _typed(raw["minimum_rows_per_corpus"], int, "sample.minimum_rows_per_corpus")
    if minimum_rows < 0:
        raise ConfigError(f"sample.minimum_rows_per_corpus: must be 0 or more, got {minimum_rows}.")
    return SampleConfig(
        fraction=fraction,
        minimum_rows_per_corpus=minimum_rows,
        seed=_typed(raw["seed"], int, "sample.seed"),
        shard_size=_positive(raw["shard_size"], "sample.shard_size"),
    )


def _report(raw: Any) -> ReportConfig:
    raw = _mapping(raw, "report")
    _check_keys(raw, "report", ("length_bands",))
    bands = raw["length_bands"]
    if not isinstance(bands, list) or not bands:
        raise ConfigError("report.length_bands: expected a non-empty list of band edges.")
    bands = [_positive(edge, f"report.length_bands[{index}]") for index, edge in enumerate(bands)]
    if sorted(set(bands)) != bands:
        raise ConfigError(f"report.length_bands: the edges must increase, got {bands}.")
    return ReportConfig(length_bands=tuple(bands))


def _slurm(raw: Any, where: str) -> SlurmConfig:
    raw = _mapping(raw, where)
    _check_keys(raw, where, ("partition", "time", "mem_gb", "cpus"), ("gres",))
    gres = raw.get("gres")
    return SlurmConfig(
        partition=_typed(raw["partition"], str, f"{where}.partition"),
        time=_typed(raw["time"], str, f"{where}.time"),
        mem_gb=_positive(raw["mem_gb"], f"{where}.mem_gb"),
        cpus=_positive(raw["cpus"], f"{where}.cpus"),
        gres=None if gres is None else _typed(gres, str, f"{where}.gres"),
    )


def _condition(raw: Any, where: str) -> Condition:
    raw = _mapping(raw, where)
    operators = [key for key in raw if key != "column"]
    if "column" not in raw or len(operators) != 1:
        raise ConfigError(f"{where}: expected {{column: <name>, <operator>: <value>}}, got {raw!r}.")
    operator = operators[0]
    if operator not in CONDITION_OPERATORS:
        raise ConfigError(f"{where}: unknown operator '{operator}'. Allowed: {', '.join(CONDITION_OPERATORS)}.")
    value = raw[operator]
    if operator == "in" and (not isinstance(value, list) or not value):
        raise ConfigError(f"{where}.in: expected a non-empty list of values.")
    if operator in ("at_least", "at_most"):
        _typed(value, float, f"{where}.{operator}")
    if operator in ("drop_top_fraction", "drop_bottom_fraction"):
        if not 0 <= _typed(value, float, f"{where}.{operator}") < 1:
            raise ConfigError(f"{where}.{operator}: must be at least 0 and below 1, got {value}.")
    if operator in ("keep_top_rows", "keep_bottom_rows"):
        _positive(value, f"{where}.{operator}")
    return Condition(column=_typed(raw["column"], str, f"{where}.column"), operator=operator, value=value)


def _filter(name: str, raw: Any, declaration: StepDeclaration, where: str) -> FilterConfig:
    raw = _mapping(raw, where)
    _check_keys(raw, where, _FILTER_REQUIRED, _FILTER_OPTIONAL + tuple(declaration.filter_settings))
    conditions = raw.get("keep", [])
    if not isinstance(conditions, list):
        raise ConfigError(f"{where}.keep: expected a list of conditions.")
    missing = raw.get("missing", "stop")
    if missing not in MISSING_POLICIES:
        raise ConfigError(f"{where}.missing: expected one of {', '.join(MISSING_POLICIES)}, got {missing!r}.")
    return FilterConfig(
        name=name,
        input=_row_list_names(raw["input"], f"{where}.input"),
        conditions=tuple(_condition(item, f"{where}.keep[{index}]") for index, item in enumerate(conditions)),
        missing=missing,
        settings=_settings(raw, declaration.filter_settings, where),
    )


def _step(raw: Any, where: str, steps_dir: str) -> StepConfig:
    raw = _mapping(raw, where)
    for key in ("name", "type"):
        if key not in raw:
            raise ConfigError(f"{where}: missing key '{key}'.")
    name = _identifier(raw["name"], f"{where}.name")
    where = f"steps[{name}]"
    step_type = _identifier(raw["type"], f"{where}.type")
    declaration = read_step_declaration(step_type, steps_dir)
    _check_keys(raw, where, _STEP_REQUIRED, _STEP_OPTIONAL + tuple(declaration.step_settings))
    settings = _settings(raw, declaration.step_settings, where)
    filters = {}
    for filter_name, filter_raw in _mapping(raw.get("filters", {}), f"{where}.filters").items():
        _identifier(filter_name, f"{where}.filters")
        filters[filter_name] = _filter(filter_name, filter_raw, declaration, f"{where}.filters.{filter_name}")
    return StepConfig(
        name=name,
        type=step_type,
        input=_row_list_names(raw["input"], f"{where}.input"),
        slurm=_slurm(raw["slurm"], f"{where}.slurm"),
        array_tasks=_positive(raw.get("array_tasks", 1), f"{where}.array_tasks"),
        settings=settings,
        filters=filters,
        fingerprint=step_fingerprint(step_type, settings, declaration.fingerprint_settings),
        has_own_environment=declaration.has_own_environment,
    )


def check_row_list_name(name: str, steps: Tuple[StepConfig, ...], where: str) -> None:
    """Fail unless ``name`` is ``all``, ``subsets/<name>`` or the ``<step>/<filter>`` of a configured filter.

    Whether a subset has been built is checked when the row list is read (``rows.resolve_row_list``):
    subsets are recipes outside the pipeline yaml.
    """
    if name == ALL_ROWS:
        return
    if name.startswith(SUBSET_PREFIX):
        _name(name[len(SUBSET_PREFIX):], where)
        return
    step_name, separator, filter_name = name.partition("/")
    known = {f"{step.name}/{filter_name}" for step in steps for filter_name in step.filters}
    if not separator or name not in known:
        raise ConfigError(
            f"{where}: '{name}' names no row list. Use 'all', 'subsets/<name>' or one of: "
            f"{', '.join(sorted(known)) or 'no filters are configured'}."
        )


def sample_requested() -> bool:
    """Whether this command addresses the sample: ``SAMPLE=1`` in the environment."""
    return os.environ.get("SAMPLE", "") == "1"


def parse_pipeline(
    raw: Any,
    sample: Optional[bool] = None,
    steps_dir: str = DEFAULT_STEPS_DIR,
    path: Optional[str] = None,
) -> PipelineConfig:
    """Check a parsed pipeline yaml and return it as dataclasses.

    ``sample`` True addresses the sample: the pipeline name gets ``_sample`` (so it has its own work
    folder) and the ``sample:`` block's shard size applies. None reads ``SAMPLE=1`` from the environment.
    """
    raw = _mapping(_expand_environment(raw, "pipeline"), "pipeline")
    _check_keys(raw, "pipeline", _TOP_REQUIRED, _TOP_OPTIONAL)
    sample_active = sample_requested() if sample is None else sample
    sample_config = _sample(raw["sample"]) if raw.get("sample") is not None else None
    if sample_active and sample_config is None:
        raise ConfigError("SAMPLE=1 was given, but the pipeline yaml has no 'sample:' block.")

    steps_raw = raw["steps"]
    if not isinstance(steps_raw, list):
        raise ConfigError("steps: expected a list of steps.")
    steps = tuple(_step(step_raw, f"steps[{index}]", steps_dir) for index, step_raw in enumerate(steps_raw))
    names = [step.name for step in steps]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ConfigError(f"steps: duplicate step name(s) {', '.join(repeated)}.")
    for step in steps:
        for name in step.input:
            check_row_list_name(name, steps, f"steps[{step.name}].input")
        for step_filter in step.filters.values():
            where = f"steps[{step.name}].filters.{step_filter.name}"
            for name in step_filter.input:
                check_row_list_name(name, steps, f"{where}.input")
            for condition in step_filter.conditions:  # '<step>.<column>' names another step's column
                other_step, separator, _ = condition.column.partition(".")
                if separator and other_step not in names:
                    raise ConfigError(
                        f"{where}.keep: column '{condition.column}' names the step '{other_step}', which is not "
                        f"in the pipeline. Steps: {', '.join(names)}."
                    )

    ignore = raw.get("ignore") or []
    if not isinstance(ignore, list) or not all(isinstance(item, str) for item in ignore):
        raise ConfigError("ignore: expected a list of file names.")
    heldout_dir = raw.get("heldout_dir")
    name = _name(raw["name"], "name")
    shard_size = _positive(raw["shard_size"], "shard_size")
    return PipelineConfig(
        name=name + "_sample" if sample_active else name,
        raw_dir=_typed(raw["raw_dir"], str, "raw_dir"),
        work_dir=_typed(raw["work_dir"], str, "work_dir"),
        source_language=_name(raw["source_language"], "source_language"),
        target_language=_name(raw["target_language"], "target_language"),
        shard_size=sample_config.shard_size if sample_active else shard_size,
        files=_corpus_files(raw["files"]),
        ignore=tuple(ignore),
        sample=sample_config,
        sample_active=sample_active,
        report=_report(raw["report"]),
        single_job_slurm=_slurm(raw["single_job_slurm"], "single_job_slurm"),
        steps=steps,
        heldout_dir=None if heldout_dir is None else _typed(heldout_dir, str, "heldout_dir"),
        path=path,
    )


def load_pipeline(path: str, sample: Optional[bool] = None, steps_dir: str = DEFAULT_STEPS_DIR) -> PipelineConfig:
    """Read and check a pipeline yaml file. See ``parse_pipeline``."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except OSError as error:
        raise ConfigError(f"Cannot read the pipeline yaml {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    try:
        return parse_pipeline(raw, sample=sample, steps_dir=steps_dir, path=os.path.abspath(path))
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error


# ----------------------------------------------------------------------------------------------
# Saving the resolved config
# ----------------------------------------------------------------------------------------------


def to_plain(config: PipelineConfig) -> Dict[str, Any]:
    """The config as plain dictionaries and lists, for writing as yaml. It holds paths, never data."""

    def plain(value: Any) -> Any:
        if dataclasses.is_dataclass(value):
            return {item.name: plain(getattr(value, item.name)) for item in dataclasses.fields(value)}
        if isinstance(value, Mapping):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value

    return plain(config)


def git_revision(repository_dir: str = PACKAGE_DIR) -> str:
    """The commit the code is at, with ``-dirty`` when tracked files differ from it; ``unknown`` outside git."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository_dir, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=repository_dir, capture_output=True).returncode
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return revision + ("-dirty" if dirty else "")


def save_resolved(config: PipelineConfig) -> None:
    """Write the config as launched to ``<work folder>/pipeline.yaml``, and the code's commit to ``git_rev``."""
    resolved = yaml.safe_dump(to_plain(config), sort_keys=False, allow_unicode=True)
    atomic_write_text(os.path.join(config.work_folder, PIPELINE_YAML_NAME), resolved)
    atomic_write_text(os.path.join(config.work_folder, GIT_REVISION_NAME), git_revision() + "\n")


# ----------------------------------------------------------------------------------------------
# The command line of a module that works on one pipeline
# ----------------------------------------------------------------------------------------------


def command_parser(module: str) -> argparse.ArgumentParser:
    """What every such command line starts with: ``<pipeline yaml> [--sample]``. The module adds its own arguments."""
    parser = argparse.ArgumentParser(prog=f"python -m dataset_preprocessing.core.{module}")
    parser.add_argument("pipeline_yaml")
    parser.add_argument("--sample", action="store_true", help="address the sample (also: SAMPLE=1)")
    return parser


def run_command(
    name: str,
    parser: argparse.ArgumentParser,
    arguments: Optional[Sequence[str]],
    run: Callable[[PipelineConfig, argparse.Namespace], None],
) -> int:
    """Load the pipeline of a command line and call ``run(pipeline, options)``. Returns the exit code.

    A ``PipelineError`` is printed as ``<name>: <message>`` and gives 1. Jobs are told on the command
    line which pipeline they address (``--sample``); without it, ``SAMPLE=1`` in the environment decides.
    """
    options = parser.parse_args(arguments)
    try:
        run(load_pipeline(options.pipeline_yaml, sample=True if options.sample else None), options)
    except PipelineError as error:
        print(f"{name}: {error}", file=sys.stderr)
        return 1
    return 0
