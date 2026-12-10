"""Tests for core/ingest.py (features/17_dataset_preprocessing, todo C). Made-up files and sentences only.

Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_ingest.py
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import config, ingest, rows, store  # noqa: E402
from dataset_preprocessing.core.ingest import IngestError  # noqa: E402
from dataset_preprocessing.core.testing_support import expect_error, run_tests  # noqa: E402

# Made-up corpora. The names follow the three patterns of the real raw folder:
# <corpus>-jpn-zho with .zho, <corpus>-jpn-zho_CN with .zho_CN, and <corpus>-zho-jpn with .zho.
CORPORA = [
    (1, "first", "MadeUp-first-v1-jpn-zho.jpn", "MadeUp-first-v1-jpn-zho.zho", 5),
    (2, "second", "MadeUp-second-v1-jpn-zho_CN.jpn", "MadeUp-second-v1-jpn-zho_CN.zho_CN", 3),
    (7, "third", "MadeUp-third-2-zho-jpn.jpn", "MadeUp-third-2-zho-jpn.zho", 4),
]


def source_line(corpus, number):
    return f"作り物の文 {corpus} {number} です。"


def target_line(corpus, number):
    return f"这是编造的句子 {corpus} {number}。"


def write_raw(raw_dir, name, lines, ending="\n"):
    with open(os.path.join(raw_dir, name), "w", encoding="utf-8", newline="") as handle:
        handle.write("".join(line + ending for line in lines))


def made_up_raw(corpora=CORPORA):
    raw_dir = tempfile.mkdtemp(prefix="raw_")
    for _, corpus, source, target, lines in corpora:
        write_raw(raw_dir, source, [source_line(corpus, number) for number in range(1, lines + 1)])
        write_raw(raw_dir, target, [target_line(corpus, number) for number in range(1, lines + 1)])
    return raw_dir


def pipeline_for(raw_dir, corpora=CORPORA, use_sample=False, shard_size=4, **changes):
    raw = {
        "name": "made_up",
        "raw_dir": raw_dir,
        "work_dir": tempfile.mkdtemp(prefix="work_"),
        "source_language": "jpn",
        "target_language": "zho",
        "shard_size": shard_size,
        "sample": {"fraction": 0.1, "minimum_rows_per_corpus": 2, "seed": 1, "shard_size": 3},
        "report": {"sample_rows": 0, "length_bands": [10]},
        "single_job_slurm": {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1},
        "files": [
            {"file_id": file_id, "corpus": corpus, "source": source, "target": target}
            for file_id, corpus, source, target, _ in corpora
        ],
        "steps": [],
    }
    raw.update(changes)
    return config.parse_pipeline(raw, sample=use_sample)


def shard_rows(pipeline):
    """Every ingested row as (file_id, line, source text, target text), in shard order."""
    work_folder = store.WorkFolder(pipeline.work_folder)
    result = []
    for shard in work_folder.shard_indices():
        file_id, line = rows.split_row_keys(work_folder.read_shard_rows(shard))
        source = work_folder.read_shard_text(shard, pipeline.source_language)
        target = work_folder.read_shard_text(shard, pipeline.target_language)
        assert len(source) == len(target) == len(file_id), "a shard's two sides and its row ids must have one length"
        result.extend(zip(file_id.tolist(), line.tolist(), source, target))
    return result


def raw_line(raw_dir, name, number):
    """Line ``number`` (from 1) of a raw file, split on the line feed only, as ``sed -n '<n>p'`` shows it."""
    with open(os.path.join(raw_dir, name), encoding="utf-8", newline="\n") as handle:
        return handle.read().split("\n")[number - 1]


def test_full_ingest_writes_shards_files_table_and_manifest():
    raw_dir = made_up_raw()
    pipeline = pipeline_for(raw_dir)
    summary = ingest.ingest(pipeline)
    assert summary.rows == 12 and summary.shards == 3 and not summary.skipped_empty and not summary.warnings
    assert summary.rows_per_corpus == {"first": 5, "second": 3, "third": 4}

    work_folder = store.WorkFolder(pipeline.work_folder)
    assert sorted(os.listdir(work_folder.shards_dir)) == [
        "files.tsv", "manifest.json",
        "shard-00000.jpn", "shard-00000.parquet", "shard-00000.zho",
        "shard-00001.jpn", "shard-00001.parquet", "shard-00001.zho",
        "shard-00002.jpn", "shard-00002.parquet", "shard-00002.zho",
    ]
    # rows are in the order of the yaml's file list; shards are consecutive blocks and cross file boundaries
    ingested = shard_rows(pipeline)
    assert [(file_id, line) for file_id, line, _, _ in ingested] == (
        [(1, n) for n in range(1, 6)] + [(2, n) for n in range(1, 4)] + [(7, n) for n in range(1, 5)]
    )
    assert work_folder.read_shard_rows(1).tolist() == rows.row_keys([1, 2, 2, 2], [5, 1, 2, 3]).tolist()
    # every shard line equals the raw line its row id names, on both sides
    names = {file_id: (source, target) for file_id, _, source, target, _ in CORPORA}
    for file_id, line, source, target in ingested:
        assert source == raw_line(raw_dir, names[file_id][0], line)
        assert target == raw_line(raw_dir, names[file_id][1], line)
    assert ingested[5][2] == source_line("second", 1) and ingested[5][3] == target_line("second", 1)

    records = work_folder.read_files_table()
    assert [(r.file_id, r.corpus, r.source, r.target, r.lines) for r in records] == [
        (file_id, corpus, source, target, lines) for file_id, corpus, source, target, lines in CORPORA
    ]
    with open(work_folder.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["rows"] == 12 and manifest["shard_size"] == 4 and manifest["sample"] is None
    assert manifest["shards"] == [
        {"shard": 0, "rows": 4, "first_row": [1, 1], "last_row": [1, 4]},
        {"shard": 1, "rows": 4, "first_row": [1, 5], "last_row": [2, 3]},
        {"shard": 2, "rows": 4, "first_row": [7, 1], "last_row": [7, 4]},
    ]
    second = manifest["files"][1]
    assert second["file_id"] == 2 and second["lines"] == 3 and second["rows_ingested"] == 3
    assert second["target"]["name"] == "MadeUp-second-v1-jpn-zho_CN.zho_CN"
    assert second["target"]["bytes"] == os.path.getsize(os.path.join(raw_dir, second["target"]["name"]))
    assert store.WorkFolder(pipeline.work_folder).all_row_keys().size == 12  # the row list 'all'
    assert "rows: 12" in ingest.format_summary(pipeline, summary)


def test_unlisted_and_absent_files_are_refused():
    raw_dir = made_up_raw()
    write_raw(raw_dir, "MadeUp-extra-v1-jpn-zho.jpn", ["作り物"])
    pipeline = pipeline_for(raw_dir)
    expect_error(IngestError, lambda: ingest.ingest(pipeline), "MadeUp-extra-v1-jpn-zho.jpn", "neither listed")
    assert not os.path.exists(store.WorkFolder(pipeline.work_folder).shards_dir)  # nothing was written

    # ignored by exact name, or by a pattern (the raw folder holds .valid.* markers and a .meta.jsonl.gz)
    for name in (".valid.MadeUp-first-v1-jpn-zho", "MadeUp-first-v1-jpn-zho.meta.jsonl.gz"):
        write_raw(raw_dir, name, [])
    ignoring = pipeline_for(raw_dir, ignore=["MadeUp-extra-v1-jpn-zho.jpn", ".valid.*", "*.meta.jsonl.gz"])
    assert ingest.ingest(ignoring).rows == 12
    still_unlisted = pipeline_for(raw_dir, ignore=[".valid.*", "*.meta.jsonl.gz"])
    expect_error(IngestError, lambda: ingest.ingest(still_unlisted), "MadeUp-extra-v1-jpn-zho.jpn")

    raw_dir = made_up_raw()
    os.remove(os.path.join(raw_dir, "MadeUp-third-2-zho-jpn.zho"))
    expect_error(IngestError, lambda: ingest.ingest(pipeline_for(raw_dir)), "MadeUp-third-2-zho-jpn.zho", "not in")
    expect_error(IngestError, lambda: ingest.ingest(pipeline_for("/made/up/absent/folder")), "does not exist")


def test_unequal_line_counts_are_refused_before_anything_is_written():
    raw_dir = made_up_raw()
    write_raw(raw_dir, "MadeUp-third-2-zho-jpn.zho", [target_line("third", number) for number in range(1, 4)])
    pipeline = pipeline_for(raw_dir)
    expect_error(IngestError, lambda: ingest.ingest(pipeline), "third", "4 lines", "has 3", "line-aligned")
    assert not os.path.exists(store.WorkFolder(pipeline.work_folder).shards_dir)  # not even the first corpus


def test_an_existing_ingest_is_refused():
    raw_dir = made_up_raw()
    pipeline = pipeline_for(raw_dir)
    ingest.ingest(pipeline)
    work_folder = store.WorkFolder(pipeline.work_folder)
    before = os.path.getmtime(work_folder.shard_rows(0))
    expect_error(IngestError, lambda: ingest.ingest(pipeline), "already ingested", "manifest.json")
    assert os.path.getmtime(work_folder.shard_rows(0)) == before  # untouched

    # shards without a manifest: an ingest that was killed. It is not written over either.
    os.remove(work_folder.manifest)
    expect_error(IngestError, lambda: ingest.ingest(pipeline), "did not finish", "Remove that folder")


def test_an_empty_file_pair_is_skipped_and_reported():
    corpora = CORPORA + [(9, "empty", "MadeUp-empty-1-jpn-zho.jpn", "MadeUp-empty-1-jpn-zho.zho", 0)]
    raw_dir = made_up_raw(corpora)
    pipeline = pipeline_for(raw_dir, corpora)
    summary = ingest.ingest(pipeline)
    assert summary.rows == 12 and summary.skipped_empty == ("empty",) and summary.rows_per_corpus["empty"] == 0
    assert "skipped" in ingest.format_summary(pipeline, summary)
    assert all(file_id != 9 for file_id, _, _, _ in shard_rows(pipeline))
    # it is still in the table of files, with no lines
    assert [record.lines for record in store.WorkFolder(pipeline.work_folder).read_files_table()] == [5, 3, 4, 0]


def test_only_the_line_feed_ends_a_line():
    raw_dir = tempfile.mkdtemp(prefix="raw_")
    corpora = [(1, "odd", "MadeUp-odd-1-jpn-zho.jpn", "MadeUp-odd-1-jpn-zho.zho", 4)]
    # carriage returns and other Unicode line separators inside a line, a line ending in a carriage
    # return, an empty line, and a last line without a line feed
    source_lines = ["作り物\rの文", "作り物 の\u0085文\x0b終", "", "最後の作り物"]
    target_lines = ["编造的句子一\r", "编造的句子二", "编造的\x1c句子三", "最后"]
    with open(os.path.join(raw_dir, corpora[0][2]), "wb") as handle:
        handle.write("\n".join(source_lines).encode("utf-8"))  # no line feed after the last line
    with open(os.path.join(raw_dir, corpora[0][3]), "wb") as handle:
        handle.write("\n".join(target_lines).encode("utf-8") + b"\n")
    assert ingest.count_lines(os.path.join(raw_dir, corpora[0][2])) == 4
    assert ingest.count_lines(os.path.join(raw_dir, corpora[0][3])) == 4

    pipeline = pipeline_for(raw_dir, corpora)
    assert ingest.ingest(pipeline).rows == 4
    ingested = shard_rows(pipeline)
    assert [line for _, line, _, _ in ingested] == [1, 2, 3, 4]
    assert [source for _, _, source, _ in ingested] == source_lines  # the text is unchanged, and still four rows
    assert [target for _, _, _, target in ingested] == target_lines
    # the shard file itself: every line ends with exactly one line feed, and the bytes are otherwise the raw bytes
    work_folder = store.WorkFolder(pipeline.work_folder)
    with open(work_folder.shard_text(0, "jpn"), "rb") as handle:
        assert handle.read() == "".join(line + "\n" for line in source_lines).encode("utf-8")


def test_line_counts():
    folder = tempfile.mkdtemp()
    cases = {b"": 0, b"\n": 1, b"one": 1, b"one\n": 1, b"one\ntwo": 2, b"one\n\n": 2, b"one\r\ntwo\rthree\n": 2}
    for content, expected in cases.items():
        path = os.path.join(folder, "lines")
        with open(path, "wb") as handle:
            handle.write(content)
        assert ingest.count_lines(path) == expected, (content, ingest.count_lines(path))


def test_invalid_utf8_is_refused_with_the_file_and_line():
    raw_dir = made_up_raw()
    with open(os.path.join(raw_dir, "MadeUp-second-v1-jpn-zho_CN.zho_CN"), "wb") as handle:
        handle.write("编造一\n".encode("utf-8") + b"\xff\xfe broken\n" + "编造三\n".encode("utf-8"))
    expect_error(
        IngestError, lambda: ingest.ingest(pipeline_for(raw_dir)), "MadeUp-second-v1-jpn-zho_CN.zho_CN, line 2", "UTF-8"
    )


def test_sampling_takes_the_same_lines_on_both_sides():
    corpora = [
        (1, "large", "MadeUp-large-1-jpn-zho.jpn", "MadeUp-large-1-jpn-zho.zho", 400),
        (2, "small", "MadeUp-small-1-jpn-zho.jpn", "MadeUp-small-1-jpn-zho.zho", 9),
        (3, "tiny", "MadeUp-tiny-1-jpn-zho.jpn", "MadeUp-tiny-1-jpn-zho.zho", 1),
        (4, "empty", "MadeUp-empty-1-jpn-zho.jpn", "MadeUp-empty-1-jpn-zho.zho", 0),
    ]
    raw_dir = made_up_raw(corpora)
    sample_pipeline = pipeline_for(raw_dir, corpora, use_sample=True)
    assert sample_pipeline.name == "made_up_sample" and sample_pipeline.shard_size == 3
    summary = ingest.ingest(sample_pipeline)
    # fraction 0.1 of 400 lines; at least 2 rows per corpus; all of a corpus that has fewer
    assert summary.rows_per_corpus == {"large": 40, "small": 2, "tiny": 1, "empty": 0}
    assert summary.shards == 15 and summary.skipped_empty == ("empty",)

    sampled = shard_rows(sample_pipeline)
    ids = [(file_id, line) for file_id, line, _, _ in sampled]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)  # in file order, no line twice
    large_lines = [line for file_id, line in ids if file_id == 1]
    assert large_lines != list(range(1, 41)) and max(large_lines) > 100  # not the first lines of the file
    # both sides hold the line the row id names: the made-up lines carry their own number
    for file_id, line, source, target in sampled:
        corpus = {1: "large", 2: "small", 3: "tiny"}[file_id]
        assert source == source_line(corpus, line) and target == target_line(corpus, line)

    # the same seed gives the same lines; another seed gives others
    again = pipeline_for(raw_dir, corpora, use_sample=True)
    ingest.ingest(again)
    assert shard_rows(again) == sampled
    other_seed = pipeline_for(
        raw_dir, corpora, use_sample=True, sample={"fraction": 0.1, "minimum_rows_per_corpus": 2, "seed": 2, "shard_size": 3}
    )
    ingest.ingest(other_seed)
    assert [(f, n) for f, n, _, _ in shard_rows(other_seed) if f == 1] != [(f, n) for f, n in ids if f == 1]

    # a sampled row has the same id, and the same text, as in the full ingest
    full_pipeline = pipeline_for(raw_dir, corpora, use_sample=False)
    ingest.ingest(full_pipeline)
    full = {(file_id, line): (source, target) for file_id, line, source, target in shard_rows(full_pipeline)}
    assert len(full) == 410
    for file_id, line, source, target in sampled:
        assert full[(file_id, line)] == (source, target)
    with open(store.WorkFolder(sample_pipeline.work_folder).manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["sample"] == {"fraction": 0.1, "minimum_rows_per_corpus": 2, "seed": 1}
    assert manifest["files"][0]["lines"] == 400 and manifest["files"][0]["rows_ingested"] == 40


def test_sampled_lines():
    lines = ingest.sampled_lines(10_000, file_id=3, fraction=0.001, minimum_rows=200, seed=1)
    assert len(lines) == 200 and lines == sorted(set(lines)) and 1 <= lines[0] and lines[-1] <= 10_000
    assert lines == ingest.sampled_lines(10_000, file_id=3, fraction=0.001, minimum_rows=200, seed=1)
    assert lines != ingest.sampled_lines(10_000, file_id=4, fraction=0.001, minimum_rows=200, seed=1)  # per file
    assert len(ingest.sampled_lines(1_000_000, 1, 0.001, 200, 1)) == 1000  # the fraction, above the minimum
    assert len(ingest.sampled_lines(1_500, 1, 0.001, 0, 1)) == 2  # rounded up
    assert ingest.sampled_lines(150, 1, 0.001, 200, 1) == list(range(1, 151))  # a small file: every line
    assert ingest.sampled_lines(0, 1, 0.001, 200, 1) == []


def test_a_changed_raw_file_is_reported():
    raw_dir = made_up_raw()
    pipeline = pipeline_for(raw_dir)
    ingest.ingest(pipeline)
    assert ingest.changed_raw_files(pipeline) == []
    write_raw(raw_dir, "MadeUp-first-v1-jpn-zho.jpn", ["作り物の文が変わった"] * 5)  # another size
    os.remove(os.path.join(raw_dir, "MadeUp-third-2-zho-jpn.zho"))
    changed = ingest.changed_raw_files(pipeline)
    assert len(changed) == 2
    assert changed[0].startswith("MadeUp-first-v1-jpn-zho.jpn: size or modification time changed")
    assert changed[1].startswith("MadeUp-third-2-zho-jpn.zho: no longer there")
    expect_error(IngestError, lambda: ingest.changed_raw_files(pipeline_for(raw_dir)), "Nothing has been ingested")


def test_many_shards_give_a_warning():
    raw_dir = made_up_raw()
    limit = ingest.SHARD_COUNT_WARNING
    ingest.SHARD_COUNT_WARNING = 5
    try:
        few = ingest.ingest(pipeline_for(raw_dir, shard_size=4))  # 3 shards
        many = ingest.ingest(pipeline_for(raw_dir, shard_size=2))  # 6 shards
    finally:
        ingest.SHARD_COUNT_WARNING = limit
    assert not few.warnings and many.shards == 6
    assert len(many.warnings) == 1 and "6 shards" in many.warnings[0] and "shard_size" in many.warnings[0]


def test_command_line():
    import contextlib
    import io

    import yaml

    raw_dir = made_up_raw()
    pipeline = pipeline_for(raw_dir)
    path = os.path.join(tempfile.mkdtemp(), "made_up.yaml")
    raw = config.to_plain(pipeline)
    document = {key: raw[key] for key in ("name", "raw_dir", "work_dir", "source_language", "target_language", "shard_size")}
    document["report"] = {"sample_rows": 0, "length_bands": [10]}
    document["single_job_slurm"] = raw["single_job_slurm"]
    document["single_job_slurm"].pop("gres")
    document["files"] = raw["files"]
    document["steps"] = []
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle)

    before = os.environ.pop("SAMPLE", None)
    try:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            assert ingest.main([path]) == 0
            assert ingest.main([path]) == 1  # already ingested
            assert ingest.main([]) == 2
    finally:
        if before is not None:
            os.environ["SAMPLE"] = before
    printed = output.getvalue()
    assert "rows: 12" in printed and "first" in printed and "作り物" not in printed  # counts, never text
    assert "already ingested" in errors.getvalue()
    assert os.path.isfile(os.path.join(pipeline.work_folder, "pipeline.yaml"))  # the resolved config is saved
    assert os.path.isfile(os.path.join(pipeline.work_folder, "git_rev"))


if __name__ == "__main__":
    run_tests(globals())
