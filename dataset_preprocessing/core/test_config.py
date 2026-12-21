"""Tests for core/config.py. Made-up pipelines only.

Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_config.py
"""

import copy
import os
import sys
import tempfile

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import config  # noqa: E402
from dataset_preprocessing.core.config import ConfigError  # noqa: E402
from dataset_preprocessing.core.testing_support import expect_error, make_steps_dir, pipeline_dict, run_tests  # noqa: E402

STEPS_DIR = make_steps_dir()


def parse(raw, sample=False):
    return config.parse_pipeline(raw, sample=sample, steps_dir=STEPS_DIR)


def changed(**changes):
    """The made-up pipeline with top-level keys replaced."""
    raw = pipeline_dict()
    raw.update(changes)
    return raw


def with_step(index, **changes):
    """The made-up pipeline with keys of one step replaced; a value of ``...`` deletes the key."""
    raw = pipeline_dict()
    for key, value in changes.items():
        if value is ...:
            raw["steps"][index].pop(key)
        else:
            raw["steps"][index][key] = value
    return raw


def test_valid_pipeline_is_read():
    pipeline = parse(pipeline_dict())
    assert pipeline.name == "made_up" and pipeline.shard_size == 100 and not pipeline.sample_active
    assert pipeline.work_folder == "/made/up/work/made_up"
    assert [(f.file_id, f.corpus, f.target) for f in pipeline.files] == [
        (1, "first_corpus", "first.zho"),
        (2, "second_corpus-v1.1", "second.zho_CN"),
    ]
    assert pipeline.ignore == ("notes.meta.jsonl.gz",)
    assert pipeline.report.length_bands == (10, 20, 40)
    assert pipeline.single_job_slurm.partition == "cpu" and pipeline.single_job_slurm.gres is None

    lengths, quality = pipeline.steps
    assert lengths.input == ("all",) and lengths.array_tasks == 1 and lengths.settings == {}
    assert lengths.environment == "cpu" and not lengths.has_own_environment
    assert quality.input == ("lengths/basic",) and quality.array_tasks == 4
    assert quality.slurm.gres == "gpu:a100:1" and quality.slurm.mem_gb == 16
    assert quality.environment == "scored" and quality.has_own_environment
    # step settings: the yaml's value, and the declared defaults for the rest
    assert quality.settings == {"model": "made-up/checkpoint", "batch_size": 8, "precision": "half"}

    basic = pipeline.filter("lengths", "basic")
    assert basic.input == ("all",) and basic.missing == "stop" and basic.settings == {}
    assert [(c.column, c.operator, c.value) for c in basic.conditions] == [("characters", "at_least", 1)]
    upper_half = pipeline.filter("quality", "upper_half")
    assert upper_half.input == ("lengths/basic", "all") and upper_half.missing == "drop"
    assert upper_half.settings == {"strict": True}
    assert upper_half.conditions[0].operator == "drop_bottom_fraction"
    expect_error(ConfigError, lambda: pipeline.step("absent"), "No step named 'absent'")
    expect_error(ConfigError, lambda: pipeline.filter("lengths", "absent"), "no filter 'absent'")


def test_unknown_key_fails_at_every_level():
    expect_error(ConfigError, lambda: parse(changed(shard_sise=5)), "unknown key(s) shard_sise")
    expect_error(ConfigError, lambda: parse(with_step(0, batch_size=4)), "steps[lengths]", "batch_size")
    expect_error(ConfigError, lambda: parse(with_step(1, modle="x")), "steps[quality]", "modle")

    raw = pipeline_dict()
    raw["steps"][1]["slurm"]["memory"] = 8
    expect_error(ConfigError, lambda: parse(raw), "steps[quality].slurm", "memory")
    raw = pipeline_dict()
    raw["steps"][0]["filters"]["basic"]["strict"] = True  # declared by the other step type only
    expect_error(ConfigError, lambda: parse(raw), "filters.basic", "strict")
    raw = pipeline_dict()
    raw["steps"][0]["filters"]["basic"]["keep"] = [{"column": "characters", "more_than": 1}]
    expect_error(ConfigError, lambda: parse(raw), "unknown operator 'more_than'")
    raw = pipeline_dict()
    raw["steps"][0]["filters"]["basic"]["keep"] = [{"column": "characters", "at_least": 1, "at_most": 9}]
    expect_error(ConfigError, lambda: parse(raw), "keep[0]")
    raw = pipeline_dict()
    raw["sample"]["rows"] = 10
    expect_error(ConfigError, lambda: parse(raw), "sample", "rows")
    raw = pipeline_dict()
    raw["report"]["charts"] = True
    expect_error(ConfigError, lambda: parse(raw), "report", "charts")
    raw = pipeline_dict()
    raw["files"][0]["lines"] = 3
    expect_error(ConfigError, lambda: parse(raw), "files[0]", "lines")


def test_missing_keys_and_wrong_types_fail():
    raw = pipeline_dict()
    del raw["shard_size"]
    expect_error(ConfigError, lambda: parse(raw), "missing key(s) shard_size")
    expect_error(ConfigError, lambda: parse(with_step(1, model=...)), "steps[quality]", "missing key 'model'")
    expect_error(ConfigError, lambda: parse(with_step(1, slurm=...)), "steps[quality]", "slurm")
    expect_error(ConfigError, lambda: parse(with_step(1, batch_size="large")), "batch_size", "expected int")
    expect_error(ConfigError, lambda: parse(with_step(1, batch_size=True)), "batch_size", "expected int")
    expect_error(ConfigError, lambda: parse(with_step(1, array_tasks=0)), "array_tasks", "at least 1")
    expect_error(ConfigError, lambda: parse(changed(shard_size="many")), "shard_size", "expected int")
    raw = pipeline_dict()
    raw["report"]["length_bands"] = [20, 10]
    expect_error(ConfigError, lambda: parse(raw), "length_bands", "increase")
    raw = pipeline_dict()
    raw["steps"][0]["filters"]["basic"]["missing"] = "ignore"
    expect_error(ConfigError, lambda: parse(raw), "missing", "stop, drop")
    raw = pipeline_dict()
    raw["steps"][1]["filters"]["upper_half"]["keep"] = [{"column": "score", "drop_bottom_fraction": 1.5}]
    expect_error(ConfigError, lambda: parse(raw), "drop_bottom_fraction", "below 1")


def test_environment_variables_are_expanded_and_a_missing_one_fails():
    os.environ["MADE_UP_WORK_DIR"] = "/made/up/elsewhere"
    os.environ.pop("MADE_UP_ABSENT_DIR", None)
    pipeline = parse(changed(work_dir="${env:MADE_UP_WORK_DIR}", heldout_dir="${env:MADE_UP_WORK_DIR}/heldout"))
    assert pipeline.work_dir == "/made/up/elsewhere" and pipeline.heldout_dir == "/made/up/elsewhere/heldout"
    assert parse(pipeline_dict()).heldout_dir is None
    expect_error(ConfigError, lambda: parse(changed(raw_dir="${env:MADE_UP_ABSENT_DIR}")), "MADE_UP_ABSENT_DIR", "raw_dir")
    # also inside a step
    expect_error(ConfigError, lambda: parse(with_step(1, model="${env:MADE_UP_ABSENT_DIR}/x")), "MADE_UP_ABSENT_DIR")


def test_sample_changes_the_name_and_the_shard_size():
    pipeline = parse(pipeline_dict(), sample=True)
    assert pipeline.name == "made_up_sample" and pipeline.sample_active and pipeline.shard_size == 3
    assert pipeline.work_folder == "/made/up/work/made_up_sample"
    assert pipeline.sample.fraction == 0.5 and pipeline.sample.minimum_rows_per_corpus == 2

    raw = pipeline_dict()
    del raw["sample"]
    assert not parse(raw).sample_active  # a pipeline without a sample block is fine without SAMPLE=1
    expect_error(ConfigError, lambda: parse(raw, sample=True), "SAMPLE=1", "sample:")

    # sample=None reads SAMPLE=1 from the environment
    before = os.environ.pop("SAMPLE", None)
    try:
        assert config.parse_pipeline(pipeline_dict(), steps_dir=STEPS_DIR).name == "made_up"
        os.environ["SAMPLE"] = "1"
        assert config.parse_pipeline(pipeline_dict(), steps_dir=STEPS_DIR).name == "made_up_sample"
        os.environ["SAMPLE"] = "0"
        assert config.parse_pipeline(pipeline_dict(), steps_dir=STEPS_DIR).name == "made_up"
    finally:
        os.environ.pop("SAMPLE", None)
        if before is not None:
            os.environ["SAMPLE"] = before


def test_duplicates_unknown_types_and_unknown_inputs_fail():
    raw = pipeline_dict()
    raw["steps"][1]["name"] = "lengths"
    raw["steps"][1]["input"] = "all"
    raw["steps"][1]["filters"] = {}
    expect_error(ConfigError, lambda: parse(raw), "duplicate step name(s) lengths")
    raw = pipeline_dict()
    raw["files"][1]["file_id"] = 1
    expect_error(ConfigError, lambda: parse(raw), "duplicate file_id 1")
    raw = pipeline_dict()
    raw["files"][1]["corpus"] = "first_corpus"
    expect_error(ConfigError, lambda: parse(raw), "duplicate corpus first_corpus")
    expect_error(ConfigError, lambda: parse(with_step(0, type="absent_type")), "absent_type", "step.py")
    expect_error(ConfigError, lambda: parse(with_step(0, name="has.dot")), "has.dot", "not a usable name")

    # an input must be 'all' or a configured '<step>/<filter>'
    expect_error(ConfigError, lambda: parse(with_step(1, input="lengths/absent")), "'lengths/absent' names no row list")
    expect_error(ConfigError, lambda: parse(with_step(1, input="lengths")), "'lengths' names no row list")
    expect_error(ConfigError, lambda: parse(with_step(1, input=[])), "input")
    raw = pipeline_dict()
    raw["steps"][1]["filters"]["upper_half"]["input"] = ["quality/absent"]
    expect_error(ConfigError, lambda: parse(raw), "filters.upper_half.input", "quality/absent")
    expect_error(ConfigError, lambda: parse(with_step(1, input="subsets/pool")), "'subsets/pool' names no row list")
    assert parse(with_step(1, input=["all", "quality/upper_half"])).steps[1].input == ("all", "quality/upper_half")


def test_fingerprint_changes_only_with_what_produces_the_values():
    reference = parse(pipeline_dict()).steps[1].fingerprint
    assert reference == parse(pipeline_dict()).steps[1].fingerprint  # the same config, the same fingerprint

    # the checkpoint, the precision and the step type change it
    assert parse(with_step(1, model="made-up/other-checkpoint")).steps[1].fingerprint != reference
    assert parse(with_step(1, precision="full")).steps[1].fingerprint != reference
    plain, scored = parse(pipeline_dict()).steps
    assert plain.fingerprint != scored.fingerprint
    assert config.step_fingerprint("scored", scored.settings, ("model", "precision")) == reference
    assert config.step_fingerprint("other_type", scored.settings, ("model", "precision")) != reference

    # batch size, the input rows, Slurm settings, the number of tasks, the step's name and its filters do not
    same = [
        with_step(1, batch_size=64),
        with_step(1, input="all"),
        with_step(1, array_tasks=1),
        with_step(1, name="renamed", filters={}),
        with_step(1, filters={}),
    ]
    raw = pipeline_dict()
    raw["steps"][1]["slurm"].update({"gres": "gpu:l40s:1", "time": "9:00:00", "mem_gb": 64})
    same.append(raw)
    for raw in same:
        assert parse(raw).steps[1].fingerprint == reference
    assert parse(pipeline_dict(), sample=True).steps[1].fingerprint == reference


def test_step_declaration_is_read_without_importing_the_step():
    declaration = config.read_step_declaration("scored", STEPS_DIR)
    assert declaration.step_settings == {"model": config.REQUIRED, "batch_size": 8, "precision": "half"}
    assert declaration.filter_settings == {"strict": False}
    assert declaration.fingerprint_settings == ("model", "precision") and declaration.has_own_environment
    plain = config.read_step_declaration("plain", STEPS_DIR)
    assert plain.step_settings == {} and plain.fingerprint_settings == () and not plain.has_own_environment

    steps_dir = tempfile.mkdtemp()
    os.makedirs(os.path.join(steps_dir, "broken"))
    cases = {
        'STEP_SETTINGS = {"input": 1}\n': "is a key of every step or filter already",
        'FILTER_SETTINGS = {"keep": 1}\n': "is a key of every step or filter already",
        'FINGERPRINT_SETTINGS = ["model"]\n': "not in STEP_SETTINGS",
        "STEP_SETTINGS = dict(model=1)\n": "must be a literal",
    }
    for source, fragment in cases.items():
        with open(os.path.join(steps_dir, "broken", "step.py"), "w", encoding="utf-8") as handle:
            handle.write(source)
        expect_error(ConfigError, lambda: config.read_step_declaration("broken", steps_dir), fragment)


def test_load_from_a_file_and_save_the_resolved_config():
    work_dir = tempfile.mkdtemp()
    path = os.path.join(work_dir, "pipeline_under_test.yaml")
    os.environ["MADE_UP_WORK_DIR"] = work_dir
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(pipeline_dict(work_dir="${env:MADE_UP_WORK_DIR}"), handle)
    pipeline = config.load_pipeline(path, sample=False, steps_dir=STEPS_DIR)
    assert pipeline.path == path and pipeline.work_dir == work_dir

    config.save_resolved(pipeline)
    with open(os.path.join(pipeline.work_folder, "pipeline.yaml"), encoding="utf-8") as handle:
        resolved = yaml.safe_load(handle)
    assert resolved["name"] == "made_up" and resolved["work_dir"] == work_dir  # the variable is expanded
    assert resolved["steps"][1]["settings"]["model"] == "made-up/checkpoint"
    assert resolved["steps"][1]["fingerprint"] == pipeline.steps[1].fingerprint
    assert resolved["steps"][1]["filters"]["upper_half"]["conditions"][0]["operator"] == "drop_bottom_fraction"
    with open(os.path.join(pipeline.work_folder, "git_rev"), encoding="utf-8") as handle:
        revision = handle.read().strip()
    assert revision == config.git_revision() and revision

    expect_error(ConfigError, lambda: config.load_pipeline(os.path.join(work_dir, "absent.yaml")), "Cannot read")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("name: [unclosed\n")
    expect_error(ConfigError, lambda: config.load_pipeline(path, steps_dir=STEPS_DIR), "not valid YAML")
    bad = copy.deepcopy(pipeline_dict())
    bad["unknown"] = 1
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(bad, handle)
    message = expect_error(ConfigError, lambda: config.load_pipeline(path, steps_dir=STEPS_DIR), "unknown key(s) unknown")
    assert path in message  # the error names the file


if __name__ == "__main__":
    run_tests(globals())
