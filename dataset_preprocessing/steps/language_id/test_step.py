"""Tests for steps/language_id (features/17_dataset_preprocessing, todo H).

Every line is made up and every expected value is worked out by hand in the comments. GlotLID is
replaced by a made-up model, so the tests need no model file. Run standalone inside the CPU
environment (it also runs under pytest):
    python dataset_preprocessing/steps/language_id/test_step.py

The last test is the control with the real model: made-up Japanese lines must get ``jpn_Jpan``,
Simplified Chinese ones ``cmn_Hani``, Traditional ones the label of a Chinese variety. It runs when the model file is at its place under
``$HFMT_PREPROCESS_WORK_DIR`` (the step's first run on a machine puts it there) and says so when not.
"""

import json
import math
import os
import sys
import tempfile
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_preprocessing.core import filtering, report, rows, store  # noqa: E402
from dataset_preprocessing.core.report_engine import StepPage  # noqa: E402
from dataset_preprocessing.core.step import StepError, load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    expect_error,
    load_step_module,
    made_up_modules,
    made_up_pipeline_from_pairs,
    real_step_entry,
    reload_with,
    run_tests,
)

step_module = load_step_module("language_id")
NAN = float("nan")
JPN, CMN, ENG, NONE = "jpn_Jpan", "cmn_Hani", "eng_Latn", "no_label"


class MadeUpModel:
    """Stands in for GlotLID. It looks at the first character of a line only:

    a line that holds the mark ※ gets no label; a line that starts with 東 or with a kana letter is
    Japanese (0.9); one that starts with a Han character is Mandarin (0.8); any other is English,
    with a probability a little above 1, as fastText can give.
    """

    def predict(self, texts, k=1):
        assert k == 1
        labels, probabilities = [], []
        for text in texts:
            assert text.strip(), "the step never asks the model about a side without text"
            if "※" in text:
                labels.append([])
                probabilities.append(np.array([], dtype=np.float32))
                continue
            first = text[0]
            if first == "東" or step_module.kana_characters(first):
                label, probability = JPN, 0.9
            elif step_module.han_characters(first):
                label, probability = CMN, 0.8
            else:
                label, probability = ENG, 1.00001
            labels.append(["__label__" + label])
            probabilities.append(np.array([probability], dtype=np.float32))
        return labels, probabilities


def made_up_fasttext():
    """While it is open, ``import fasttext`` gives a module whose ``load_model`` returns the made-up model."""
    return made_up_modules(fasttext=types.SimpleNamespace(load_model=lambda path: MadeUpModel()))


# (source, target, expected values). Labels follow the made-up model: the first character decides.
CASES = [
    # 1. Source 今 日 は 公 園 へ 行 き ま す 。: kana は へ き ま す = 5, Han 今 日 公 園 行 = 5. It starts with a Han
    #    character, so the made-up model calls it Mandarin although it has kana.
    #    Target 今 天 我 去 公 园 。: Han 6, no kana; 园 exists only in Simplified (1), nothing only in Traditional.
    ("今日は公園へ行きます。", "今天我去公园。", dict(
        source_label=CMN, source_label_probability=0.8, source_kana_characters=5, source_han_characters=5,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=6,
        target_traditional_only_characters=0, target_simplified_only_characters=1, target_script="simplified")),
    # 2. A Traditional target. Source こ れ は 本 で す 。: kana 5, Han 1. Target 這 是 一 本 書 。: Han 5; 這 and 書 are
    #    Traditional only (2).
    ("これは本です。", "這是一本書。", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=5, source_han_characters=1,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=5,
        target_traditional_only_characters=2, target_simplified_only_characters=0, target_script="traditional")),
    # 3. A Simplified target that holds one Traditional character. Target 我 說 这 个 问 题: 說 is Traditional only (1);
    #    这 个 问 题 are Simplified only (4). 4 is more than 1: simplified.
    ("これは問題です", "我說这个问题", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=5, source_han_characters=2,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=6,
        target_traditional_only_characters=1, target_simplified_only_characters=4, target_script="simplified")),
    # 4. The other way round. Target 這 個 問 題 说: 這 個 問 題 Traditional only (4), 说 Simplified only (1).
    ("これも問題です", "這個問題说", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=5, source_han_characters=2,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=5,
        target_traditional_only_characters=4, target_simplified_only_characters=1, target_script="traditional")),
    # 5. One of each: the two counts are equal, so the script is undetermined.
    ("これです", "這个", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=4, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=2,
        target_traditional_only_characters=1, target_simplified_only_characters=1, target_script="undetermined")),
    # 6. A target of characters that both scripts share: 0 and 0, undetermined.
    ("やまだたろう", "山田太郎", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=6, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=4,
        target_traditional_only_characters=0, target_simplified_only_characters=0, target_script="undetermined")),
    # 7. Kana in the target. Target テ ス ト 中 国: kana 3, Han 2; 国 is Simplified only (1). It starts with kana: Japanese.
    ("テスト", "テスト中国", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=3, source_han_characters=0,
        target_label=JPN, target_label_probability=0.9, target_kana_characters=3, target_han_characters=2,
        target_traditional_only_characters=0, target_simplified_only_characters=1, target_script="simplified")),
    # 8. The middle dot ・ and the long-vowel mark ー are not kana letters. Source ち ゅ う ご く ・ に ほ ん: 9 characters,
    #    8 of them kana. Target 中 国 ・ 日 本 ー: no kana, Han 4, 国 Simplified only.
    ("ちゅうごく・にほん", "中国・日本ー", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=8, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=4,
        target_traditional_only_characters=0, target_simplified_only_characters=1, target_script="simplified")),
    # 9. Half-width katakana are kana letters: ﾃ ｽ ﾄ で す = 5. Target 这 是 测 试: 这 测 试 Simplified only (3).
    ("ﾃｽﾄです", "这是测试", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=5, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=4,
        target_traditional_only_characters=0, target_simplified_only_characters=3, target_script="simplified")),
    # 10. An empty source: no label and no probability. Target 你 好: shared characters.
    ("", "你好", dict(
        source_label=NONE, source_label_probability=NAN, source_kana_characters=0, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=2,
        target_traditional_only_characters=0, target_simplified_only_characters=0, target_script="undetermined")),
    # 11. A target of whitespace only (a space and an ideographic space) is a side without text.
    ("こんにちは", " 　", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=5, source_han_characters=0,
        target_label=NONE, target_label_probability=NAN, target_kana_characters=0, target_han_characters=0,
        target_traditional_only_characters=0, target_simplified_only_characters=0, target_script="undetermined")),
    # 12. A source the model gives no label (the made-up model's mark ※).
    ("※※", "你好", dict(
        source_label=NONE, source_label_probability=NAN, source_kana_characters=0, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=2,
        target_traditional_only_characters=0, target_simplified_only_characters=0, target_script="undetermined")),
    # 13. Neither language. The model's probability of 1.00001 is stored as 1.
    ("hello", "world", dict(
        source_label=ENG, source_label_probability=1.0, source_kana_characters=0, source_han_characters=0,
        target_label=ENG, target_label_probability=1.0, target_kana_characters=0, target_han_characters=0,
        target_traditional_only_characters=0, target_simplified_only_characters=0, target_script="undetermined")),
    # 14. The iteration mark 々 is a Han character: 人 々 = 2. A source without kana: the made-up model calls it Mandarin.
    #     Target 人 们: 们 Simplified only.
    ("人々", "人们", dict(
        source_label=CMN, source_label_probability=0.8, source_kana_characters=0, source_han_characters=2,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=2,
        target_traditional_only_characters=0, target_simplified_only_characters=1, target_script="simplified")),
    # 15. A long pair. Source: 27 characters, kana こ れ は と て も い の で を え て い ま す = 15, Han 長 日 本 語 文 二 十 文
    #     字 超 = 10, and 、 。. Target: 19 characters, 17 of them Han (all but ， 。); Simplified only 这 个 长 过 个 = 5.
    ("これはとても長い日本語の文で、二十文字を超えています。", "这是一个很长的中文句子，超过了十个字。", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=15, source_han_characters=10,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=17,
        target_traditional_only_characters=0, target_simplified_only_characters=5, target_script="simplified")),
    # 16. A Japanese source of Han characters only (the made-up model knows 東). Target 东 京 都: 东 Simplified only.
    ("東京都", "东京都", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=0, source_han_characters=3,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=0, target_han_characters=3,
        target_traditional_only_characters=0, target_simplified_only_characters=1, target_script="simplified")),
    # 17. A target the model calls Mandarin that holds kana. Target 这 是 ペ ン: Han 2, kana 2, 这 Simplified only.
    ("これはペンです", "这是ペン", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=7, source_han_characters=0,
        target_label=CMN, target_label_probability=0.8, target_kana_characters=2, target_han_characters=2,
        target_traditional_only_characters=0, target_simplified_only_characters=1, target_script="simplified")),
    # 18. A target with Han characters that the model does not call Mandarin. Source え ー び ー し ー: kana え び し = 3.
    ("えーびーしー", "ABC公司", dict(
        source_label=JPN, source_label_probability=0.9, source_kana_characters=3, source_han_characters=0,
        target_label=ENG, target_label_probability=1.0, target_kana_characters=0, target_han_characters=2,
        target_traditional_only_characters=0, target_simplified_only_characters=0, target_script="undetermined")),
]
PAIRS = [(source, target) for source, target, _ in CASES]

# What the pipeline's filter jpn_cmn keeps of the 18 lines: a Japanese source, a Mandarin target without kana, and a
# target that is not Traditional. Line 1 has a source the model calls Mandarin; 2 and 4 are Traditional; 7 and 17 have
# kana in the target; 10 and 12 have a source without a label, 11 a target without one; 13 and 18 a target that is not
# Mandarin; 14 a source that is not Japanese.
KEPT = [3, 5, 6, 8, 9, 15, 16]
KEPT_WITH_TRADITIONAL = [2, 3, 4, 5, 6, 8, 9, 15, 16]


def same(found, expected):
    if isinstance(expected, float):
        return math.isnan(found) if math.isnan(expected) else abs(float(found) - expected) < 1e-6
    return type(expected)(found) == expected


def computed_pipeline(steps=None, pairs=PAIRS):
    """Ingest the made-up pairs and run ``language_id`` on them with the made-up model."""
    pipeline = made_up_pipeline_from_pairs(pairs, steps or [real_step_entry("language_id")], shard_size=4)
    with made_up_fasttext():
        model_file = load_step(pipeline.step("language_id"), pipeline).model_path()
        os.makedirs(os.path.dirname(model_file))
        open(model_file, "w").close()  # the model file is in its place, so nothing is downloaded
        compute_step(pipeline, "language_id")
    return pipeline


def kept_lines(pipeline, filter_name="jpn_cmn"):
    summary = filtering.run_filter(pipeline, "language_id", filter_name)
    return rows.split_row_keys(rows.read_row_list(summary.row_list_path))[1].tolist()


# ----------------------------------------------------------------------------------------------
# Characters and scripts
# ----------------------------------------------------------------------------------------------


def test_character_counts():
    assert step_module.kana_characters("ひらがなカタカナ") == 8 and step_module.kana_characters("ｶﾀｶﾅ") == 4
    assert step_module.kana_characters("・ー゛゜") == 0  # the middle dot, the long-vowel mark and the two sound marks
    assert step_module.kana_characters("ﾞﾟｰ") == 0  # their half-width forms
    assert step_module.kana_characters("ゃゅょっァィ") == 6  # small kana are letters
    assert step_module.kana_characters("中文 abc 123") == 0 and step_module.kana_characters("") == 0
    assert step_module.han_characters("漢字と仮名") == 4 and step_module.han_characters("々〇") == 2
    assert step_module.han_characters("𠮷野家") == 3  # 𠮷 is outside the basic plane
    assert step_module.han_characters("かな、kana。１２３") == 0


def test_script_tables():
    traditional, simplified = step_module.TRADITIONAL_ONLY, step_module.SIMPLIFIED_ONLY
    assert not traditional & simplified
    assert all(character in traditional for character in "這們說對沒國學書")
    assert all(character in simplified for character in "这们说对没国学书")
    # A character that keeps its form in some uses is in neither set: 后 is also Traditional (皇后), 乾 also Simplified (乾坤).
    assert all(character not in traditional and character not in simplified for character in "后乾干里台")
    assert all(character not in traditional and character not in simplified for character in "的是一人山田中文")
    assert step_module.traditional_only_characters("這個说") == 2 and step_module.simplified_only_characters("這個说") == 1
    # The tables as they are read: a comment line is skipped, and the first converted form comes first.
    table = step_module.read_character_table(os.path.join(step_module.OPENCC_DIR, "TSCharacters.txt"))
    assert table["這"] == ["这"] and table["乾"][0] == "干" and "乾" in table["乾"] and not any(key.startswith("#") for key in table)


def test_script_of_two_counts():
    assert step_module.script_of(2, 0) == "traditional" and step_module.script_of(0, 3) == "simplified"
    assert step_module.script_of(1, 4) == "simplified" and step_module.script_of(4, 1) == "traditional"
    assert step_module.script_of(0, 0) == "undetermined" and step_module.script_of(2, 2) == "undetermined"


def test_labels_of_the_model():
    labels, probabilities = step_module.labels_of(MadeUpModel(), ["かな", "漢字", "abc", "※"])
    assert labels == [JPN, CMN, ENG, NONE]
    assert probabilities[:3] == [np.float32(0.9), np.float32(0.8), 1.0] and math.isnan(probabilities[3])
    assert step_module.labels_of(MadeUpModel(), []) == ([], [])


# ----------------------------------------------------------------------------------------------
# The step
# ----------------------------------------------------------------------------------------------


def test_every_column_of_every_case():
    pipeline = computed_pipeline()
    columns = sorted(CASES[0][2])
    assert sorted(step_module.LanguageIdStep.columns) == columns  # every declared column is checked below
    table = store.load_table(pipeline, [f"language_id.{name}" for name in columns])
    assert len(table) == len(CASES) and table.line.tolist() == list(range(1, len(CASES) + 1))
    for position, (_, _, expected) in enumerate(CASES):
        for name in columns:
            found = table.columns[f"language_id.{name}"][position]
            assert same(found, expected[name]), f"line {position + 1}, {name}: found {found}, expected {expected[name]}"
    assert table.columns["language_id.source_kana_characters"].dtype == "int32"
    assert table.columns["language_id.source_label_probability"].dtype == "float32"
    assert table.columns["language_id.target_script"].dtype == object


def test_the_model_file_has_its_place_under_the_work_dir():
    pipeline = made_up_pipeline_from_pairs(PAIRS[:1], [real_step_entry("language_id")])
    step = load_step(pipeline.step("language_id"), pipeline)
    revision = "4f3ae7047429cd39a273cd98a64e96b26a3402d7"
    assert step.model_path() == os.path.join(pipeline.work_dir, "models", "cis-lmu--glotlid", revision, "model_v4.bin")
    assert step.model_url() == f"https://huggingface.co/cis-lmu/glotlid/resolve/{revision}/model_v4.bin"
    # The sample of the pipeline has another work folder and the same model file.
    sample = reload_with(pipeline, lambda raw: raw.update(sample={"fraction": 0.5, "minimum_rows_per_corpus": 1, "seed": 1, "shard_size": 2}), sample=True)
    assert sample.work_folder != pipeline.work_folder
    assert load_step(sample.step("language_id"), sample).model_path() == step.model_path()
    # Another file or revision is another model: the stored values become stale.
    other = reload_with(pipeline, lambda raw: raw["steps"][0].update(model_file="model_v4_small.bin"))
    assert other.step("language_id").fingerprint != pipeline.step("language_id").fingerprint


def test_filter_drops_a_traditional_target_unless_told_to_keep_it():
    pipeline = computed_pipeline()
    assert pipeline.filter("language_id", "jpn_cmn").settings == {"include_traditional": False}  # as the real yaml has it
    assert kept_lines(pipeline) == KEPT
    record = filtering.read_filter_record(store.WorkFolder(pipeline.work_folder), "language_id", "jpn_cmn")
    assert record["parameters"]["include_traditional"] is False
    # The setting is applied as a condition, recorded with the others: 16 of the 18 targets are not Traditional.
    assert record["resolved"][-1] == {"column": "language_id.target_script", "operator": "in", "value": ["simplified", "undetermined"], "rows_passing": 16}
    assert [condition["rows_passing"] for condition in record["resolved"][:3]] == [13, 14, 16]  # Japanese sources, Mandarin targets, targets without kana

    def keep_traditional(raw):
        raw["steps"][0]["filters"]["jpn_cmn"]["include_traditional"] = True

    with_traditional = reload_with(pipeline, keep_traditional)
    assert kept_lines(with_traditional) == KEPT_WITH_TRADITIONAL
    record = filtering.read_filter_record(store.WorkFolder(pipeline.work_folder), "language_id", "jpn_cmn")
    assert len(record["resolved"]) == 3 and record["parameters"]["include_traditional"] is True

    # A filter without conditions of its own still drops Traditional targets: the 2 of lines 2 and 4.
    def add_script_only(raw):
        raw["steps"][0]["filters"]["script_only"] = {"input": "all"}

    script_only = reload_with(pipeline, add_script_only)
    assert kept_lines(script_only, "script_only") == [line for line in range(1, 19) if line not in (2, 4)]


def test_the_report_page_opens_with_the_filter_and_its_setting():
    pipeline = computed_pipeline()
    page = StepPage(pipeline, "language_id")
    (preset,) = page.describe()["presets"]
    assert preset["name"] == "language_id/jpn_cmn" and preset["left_out"] == []
    assert preset["conditions"] == [
        {"column": "language_id.source_label", "in": [JPN]},
        {"column": "language_id.target_label", "in": [CMN]},
        {"column": "language_id.target_kana_characters", "at_most": 0},
        {"column": "language_id.target_script", "in": ["simplified", "undetermined"]},
    ]
    # The page's conditions keep the rows the pipeline's filter keeps.
    kept = rows.split_row_keys(page.kept_keys(conditions=preset["conditions"]))[1].tolist()
    assert kept == KEPT == kept_lines(pipeline)
    answer = page.evaluate(conditions=preset["conditions"])
    assert answer["kept"] == 7 and answer["cut"] == 11
    assert answer["columns"]["language_id.target_script"]["alone"] == 16  # what the setting keeps alone

    def keep_traditional(raw):
        raw["steps"][0]["filters"]["jpn_cmn"]["include_traditional"] = True

    (preset,) = StepPage(reload_with(pipeline, keep_traditional), "language_id").describe()["presets"]
    assert [condition["column"] for condition in preset["conditions"]] == [
        "language_id.source_label", "language_id.target_label", "language_id.target_kana_characters",
    ]


def test_a_filter_value_that_no_row_has_is_named_on_the_page():
    pipeline = computed_pipeline()

    def also_cantonese(raw):  # no made-up target is labelled Cantonese
        raw["steps"][0]["filters"]["jpn_cmn"]["keep"][1] = {"column": "target_label", "in": [CMN, "yue_Hani"]}

    with_cantonese = reload_with(pipeline, also_cantonese)
    (preset,) = StepPage(with_cantonese, "language_id").describe()["presets"]
    assert preset["conditions"][1] == {"column": "language_id.target_label", "in": [CMN]}
    assert preset["left_out"] == ["language_id.target_label: yue_Hani is not among the values the page names"]
    page = StepPage(with_cantonese, "language_id")
    assert rows.split_row_keys(page.kept_keys(conditions=preset["conditions"]))[1].tolist() == kept_lines(with_cantonese) == KEPT


def test_report_sections():
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    lengths = {"name": "length_statistics", "type": "length_statistics", "input": "all", "slurm": cpu}
    pipeline = computed_pipeline([real_step_entry("language_id"), lengths])
    out_dir = report.write_report(pipeline)  # the lengths are not computed yet
    with open(os.path.join(out_dir, "statistics.json"), encoding="utf-8") as handle:
        added = json.load(handle)["additions"]["language_id"]
    assert list(added) == [
        "Labels per dataset", "Script of the target, and kana, per dataset", "Label against characters: rows where they disagree",
        "Label and its probability by line length",
    ]
    assert added["Label and its probability by line length"]["shown"] is False

    # Labels: of the 18 sources 13 are Japanese, 2 Mandarin (lines 1, 14), 2 without a label (10, 12), 1 English (13);
    # of the targets 14 are Mandarin, 2 English (13, 18), 1 Japanese (7), 1 without a label (11). Equal counts go by name.
    labels = added["Labels per dataset"]
    assert labels["source"]["all datasets"] == {"rows": 18, "labels": {JPN: 13, CMN: 2, NONE: 2}}
    assert labels["target"]["all datasets"] == {"rows": 18, "labels": {CMN: 14, ENG: 2, JPN: 1}}
    assert labels["source"]["made_up"] == labels["source"]["all datasets"]

    # Scripts: Traditional lines 2, 4; Simplified 1, 3, 7, 8, 9, 14, 15, 16, 17; the other 7 undetermined.
    # Sources without kana: 10, 12, 13, 14, 16. Targets with kana: 7, 17.
    assert added["Script of the target, and kana, per dataset"]["all datasets"] == {
        "rows": 18, "target_traditional": 2, "target_simplified": 9, "target_undetermined": 7, "source_without_kana": 5, "target_with_kana": 2,
    }
    # Disagreements, one line each: 16 (Japanese without kana), 1 (kana, not Japanese), 17 (Mandarin with kana),
    # 18 (Han characters without kana, not Mandarin).
    disagreements = added["Label against characters: rows where they disagree"]["all datasets"]
    assert disagreements == {
        "rows": 18,
        f"source labelled {JPN}, without kana": 1,
        f"source with kana, not labelled {JPN}": 1,
        f"target labelled {CMN}, with kana": 1,
        f"target of Han characters without kana, not labelled {CMN}": 1,
    }

    # With lengths (bands up to 10, 11 to 20, over 20 characters). 16 sources have a probability (not 10 and 12).
    # 14 of them have up to 10 characters: twelve 0.9, one 1.0 (line 13) and one 0.8 (line 14): mean 12.6 / 14 = 0.9,
    # median 0.9. Line 1 has 11 characters (0.8) and line 15 has 27 (0.9).
    compute_step(pipeline, "length_statistics")
    out_dir = report.write_report(pipeline)
    with open(os.path.join(out_dir, "statistics.json"), encoding="utf-8") as handle:
        by_length = json.load(handle)["additions"]["language_id"]["Label and its probability by line length"]
    source = by_length["source"]
    assert [band["band"] for band in source] == ["up to 10", "11 to 20", "over 20"]
    assert [band["rows"] for band in source] == [14, 1, 1] and abs(source[0]["share"] - 14 / 16) < 1e-9
    assert abs(source[0]["mean"] - 0.9) < 1e-6 and abs(source[0]["median"] - 0.9) < 1e-6
    assert abs(source[1]["median"] - 0.8) < 1e-6 and abs(source[2]["median"] - 0.9) < 1e-6
    # Labelled Japanese: 12 of the 14 short sources (not lines 13 and 14), not line 1, and line 15.
    assert [band["expected_label"] for band in source] == [12, 0, 1]
    # The targets: 17 have a probability (not line 11); line 15 has 19 characters, all others up to 10.
    assert [band["rows"] for band in by_length["target"]] == [16, 1, 0] and by_length["target"][2]["median"] is None
    # Labelled Mandarin: 13 of the 16 short targets (not lines 7, 13 and 18), and line 15.
    assert [band["expected_label"] for band in by_length["target"]] == [13, 1, 0]
    with open(os.path.join(out_dir, "sections.json"), encoding="utf-8") as handle:
        sections = json.load(handle)["language_id"]
    assert [section["title"] for section in sections] == list(added)
    assert all("<table>" in section["html"] for section in sections)
    assert sections[1]["html"].count("<img ") == 1 and sections[3]["html"].count("<img ") == 2  # the charts
    assert ">labelled jpn_Jpan</th>" in sections[3]["html"] and ">labelled cmn_Hani</th>" in sections[3]["html"]
    assert "85.7 %" in sections[3]["html"] and "81.2 %" in sections[3]["html"]  # 12 of 14 short sources, 13 of 16 short targets
    assert not any(source in section["html"] or target in section["html"] for section in sections for source, target in PAIRS if source.strip())


# ----------------------------------------------------------------------------------------------
# The model file
# ----------------------------------------------------------------------------------------------


def test_the_model_file_is_downloaded_once():
    folder = tempfile.mkdtemp(prefix="download_")
    origin = os.path.join(folder, "origin.bin")
    with open(origin, "wb") as handle:
        handle.write(b"a made-up model file" * 1000)
    path = os.path.join(folder, "models", "made-up", "model.bin")
    assert step_module.ensure_file("file://" + origin, path) == path
    with open(path, "rb") as handle:
        assert handle.read() == b"a made-up model file" * 1000
    assert os.listdir(os.path.dirname(path)) == ["model.bin"]  # no mark and no temporary file are left
    os.remove(origin)
    assert step_module.ensure_file("file://" + origin, path) == path  # it is there: nothing is fetched again


def test_a_failed_download_says_what_to_do():
    folder = tempfile.mkdtemp(prefix="download_")
    path = os.path.join(folder, "model.bin")
    message = expect_error(StepError, lambda: step_module.ensure_file("file://" + os.path.join(folder, "nothing.bin"), path), "Could not download", "curl -L -o", path)
    assert "nothing.bin" in message and os.listdir(folder) == []  # the mark is gone, so the next task can try


def test_a_task_waits_for_the_one_that_downloads_and_takes_over_an_abandoned_download():
    folder = tempfile.mkdtemp(prefix="download_")
    origin = os.path.join(folder, "origin.bin")
    with open(origin, "wb") as handle:
        handle.write(b"made up")
    path = os.path.join(folder, "model.bin")
    mark = path + step_module.DOWNLOAD_MARK
    open(mark, "w").close()  # another task is downloading; its mark was touched a moment ago
    waited = []

    def another_task_finishes(seconds):  # in place of time.sleep: the other task finishes while this one waits
        waited.append(seconds)
        with open(path, "wb") as handle:
            handle.write(b"from the other task")
        os.remove(mark)

    real_sleep, step_module.time.sleep = step_module.time.sleep, another_task_finishes
    try:
        step_module.ensure_file("file://" + origin, path, pause_seconds=3)
    finally:
        step_module.time.sleep = real_sleep
    with open(path, "rb") as handle:
        assert handle.read() == b"from the other task" and waited == [3]

    # A mark that nobody touched for longer than the limit belongs to a killed task: this task downloads.
    os.remove(path)
    open(mark, "w").close()
    old = time.time() - 1000
    os.utime(mark, (old, old))
    step_module.ensure_file("file://" + origin, path, abandoned_seconds=300)
    with open(path, "rb") as handle:
        assert handle.read() == b"made up"
    assert not os.path.exists(mark)


# ----------------------------------------------------------------------------------------------
# The control with the real model
# ----------------------------------------------------------------------------------------------


def test_control_with_the_real_model():
    work_dir = os.environ.get("HFMT_PREPROCESS_WORK_DIR")
    settings = step_module.STEP_SETTINGS
    model_file = work_dir and os.path.join(work_dir, "models", settings["model"].replace("/", "--"), settings["model_revision"], settings["model_file"])
    try:
        import fasttext
    except ImportError:
        fasttext = None
    if fasttext is None or not model_file or not os.path.isfile(model_file):
        print(f"skipped: the control with the real model needs fasttext and the model file ({model_file or 'HFMT_PREPROCESS_WORK_DIR is not set'})")
        return
    model = fasttext.load_model(model_file)
    japanese = ["今日は天気がいいので、公園へ散歩に行きました。", "この本はとても面白かったです。", "駅までどのくらいかかりますか。"]
    simplified = ["今天天气很好，所以我去公园散步了。", "这本书非常有意思。", "到车站需要多长时间？"]
    traditional = ["今天天氣很好，所以我去公園散步了。", "這本書非常有意思。", "到車站需要多長時間？"]
    labels, probabilities = step_module.labels_of(model, japanese + simplified + traditional + ["Hello, how are you today?"])
    assert labels[:3] == [JPN] * 3, labels[:3]
    assert labels[3:6] == [CMN] * 3, labels[3:6]
    # A Traditional line gets the label of a Chinese variety, not always Mandarin: the third one is labelled Cantonese
    # (yue_Hani, 0.91) by model_v4.bin. The label does not show the script, and a filter on cmn_Hani alone drops such a line.
    assert all(label in ("cmn_Hani", "yue_Hani", "hak_Hani", "lzh_Hani", "wuu_Hani") for label in labels[6:9]), labels[6:9]
    assert labels[6:8] == [CMN] * 2, labels[6:8]
    assert labels[9] == ENG
    assert all(0.5 < probability <= 1.0 for probability in probabilities)
    # The script of the Chinese lines comes from their characters.
    scripts = [step_module.script_of(step_module.traditional_only_characters(line), step_module.simplified_only_characters(line)) for line in simplified + traditional]
    assert scripts == ["simplified"] * 3 + ["traditional"] * 3


if __name__ == "__main__":
    run_tests(globals())
