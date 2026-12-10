"""Tests for steps/length_statistics (features/17_dataset_preprocessing, todo F).

Every line is made up and every expected value is worked out by hand in the comments. Run
standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/steps/length_statistics/test_step.py
"""

import math
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_preprocessing.core import filtering, rows, store  # noqa: E402
from dataset_preprocessing.core.config import PACKAGE_DIR  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    load_step_module,
    made_up_pipeline_from_pairs,
    run_tests,
)

step_module = load_step_module("length_statistics")
NAN = float("nan")

# (source, target, expected values). A share is given as (non-letters, characters counted).
CASES = [
    # An ordinary pair. Source: こ れ は 猫 で す 。 = 7 characters, target: 这 是 一 只 猫 。 = 6.
    # One character of each side (。) is not a letter.
    ("これは猫です。", "这是一只猫。", dict(
        source_characters=7, target_characters=6, length_ratio=7 / 6, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(1, 7), target_non_letter_share=(1, 6), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # Full-width digits and a full-width comma inside a number. As it is the source has 15 characters:
    # ２０２４ 年 に １，０００ 人 が 来 た. After NFKC it reads 2024年に1,000人が来た: the numbers 2024 and 1000,
    # 6 letters (年 に 人 が 来 た) and 9 other characters; its longest run is 000.
    # Target 2024年有1000人来了: 13 characters, 5 letters (年 有 人 来 了), 8 others.
    ("２０２４年に１，０００人が来た", "2024年有1000人来了", dict(
        source_characters=15, target_characters=13, length_ratio=15 / 13, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(9, 15), target_non_letter_share=(8, 13), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=3, target_longest_repeated_run=3)),
    # A number in kanji on one side is not parsed: the source has the number 3, the target none.
    ("３人が来た", "三人来了", dict(
        source_characters=5, target_characters=4, length_ratio=5 / 4, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(1, 5), target_non_letter_share=(0, 4), numbers_match=False, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # The same numbers in another order match: {2, 10} on both sides.
    ("第2章と第10章", "第10章和第2章", dict(
        source_characters=8, target_characters=8, length_ratio=1.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(3, 8), target_non_letter_share=(3, 8), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # The same number twice against once does not match. Source 1と1: 3 characters, 2 of them digits.
    ("1と1", "1", dict(
        source_characters=3, target_characters=1, length_ratio=3.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(2, 3), target_non_letter_share=(1, 1), numbers_match=False, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # A decimal point against a decimal comma: both are the number 35 once the separator is removed.
    # Source 3.5キロ: 5 characters, 3 not letters (3 . 5). Target 3,5公里: 5 characters, 3 not letters.
    ("3.5キロ", "3,5公里", dict(
        source_characters=5, target_characters=5, length_ratio=1.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(3, 5), target_non_letter_share=(3, 5), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # Brackets: the corner brackets 「」 are quotation marks and not counted; full-width （） count as ().
    # Source 彼 は 「 は い 」 と 言 っ た （ 笑 ）: 13 characters, brackets ( and ) = 2; not letters: 「 」 （ ） = 4.
    # Target 他说“是的”(笑): 9 characters, brackets 2; not letters: “ ” ( ) = 4.
    ("彼は「はい」と言った（笑）", "他说“是的”(笑)", dict(
        source_characters=13, target_characters=9, length_ratio=13 / 9, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(4, 13), target_non_letter_share=(4, 9), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # Two brackets against none.
    ("【速報】ニュース", "新闻", dict(
        source_characters=8, target_characters=2, length_ratio=4.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(2, 8), target_non_letter_share=(0, 2), numbers_match=True, brackets_match=False,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # Brackets of different kinds, the same number of them: a match.
    ("[注]", "〔注〕", dict(
        source_characters=3, target_characters=3, length_ratio=1.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(2, 3), target_non_letter_share=(2, 3), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # A repeated character: ーーーー is a run of 4 (ー is a letter), ！！！ a run of 3 and not letters.
    # Source すごーーーーい！！！: 10 characters. Target 太棒了了了: a run of 3.
    ("すごーーーーい！！！", "太棒了了了", dict(
        source_characters=10, target_characters=5, length_ratio=2.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(3, 10), target_non_letter_share=(0, 5), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=4, target_longest_repeated_run=3)),
    # An empty source: no ratio and no share for that side; no numbers on either side is a match.
    ("", "你好", dict(
        source_characters=0, target_characters=2, length_ratio=NAN, source_equals_target=False, has_empty_side=True,
        source_non_letter_share=NAN, target_non_letter_share=(0, 2), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=0, target_longest_repeated_run=1)),
    # A target of whitespace only (an ideographic space and a space) is an empty side; its 2 characters are still
    # counted. NFKC turns the ideographic space into an ordinary one, so the two make a run of 2.
    ("こんにちは", "\u3000 ", dict(
        source_characters=5, target_characters=2, length_ratio=NAN, source_equals_target=False, has_empty_side=True,
        source_non_letter_share=(0, 5), target_non_letter_share=NAN, numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=2)),
    # The same string on both sides. Whitespace is left out of the share: O K 1 are counted, 1 is not a letter.
    ("O K 1", "O K 1", dict(
        source_characters=5, target_characters=5, length_ratio=1.0, source_equals_target=True, has_empty_side=False,
        source_non_letter_share=(1, 3), target_non_letter_share=(1, 3), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # No letters at all: ★★★★★ 100% has 9 characters besides the space, none a letter; the longest run is 5 stars.
    # The target has the same number, so the numbers match.
    ("★★★★★ 100%", "五星 100%", dict(
        source_characters=10, target_characters=7, length_ratio=10 / 7, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(9, 9), target_non_letter_share=(4, 6), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=5, target_longest_repeated_run=2)),
    # Full-width letters against ordinary ones: equal only after NFKC, so not the same string.
    ("ＡＢＣ", "ABC", dict(
        source_characters=3, target_characters=3, length_ratio=1.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(0, 3), target_non_letter_share=(0, 3), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # A combining mark that NFKC cannot merge into its letter (x with an acute accent): 2 characters, and the
    # mark belongs to the letter, so nothing is a non-letter.
    ("x\u0301", "x", dict(
        source_characters=2, target_characters=1, length_ratio=2.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(0, 2), target_non_letter_share=(0, 1), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # One character that NFKC expands: ㈱ becomes (株). The source is 1 character as it is; its share and its
    # brackets are counted on the 3 characters ( 株 ), two of which are not letters.
    ("㈱", "(株)", dict(
        source_characters=1, target_characters=3, length_ratio=1 / 3, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(2, 3), target_non_letter_share=(2, 3), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
    # が written as か plus a combining mark: 2 characters as it is, and the mark is not counted as a non-letter.
    # Half-width ｶﾞ in the target: 2 characters as it is, one letter after NFKC.
    ("か\u3099", "ｶﾞ", dict(
        source_characters=2, target_characters=2, length_ratio=1.0, source_equals_target=False, has_empty_side=False,
        source_non_letter_share=(0, 1), target_non_letter_share=(0, 1), numbers_match=True, brackets_match=True,
        source_longest_repeated_run=1, target_longest_repeated_run=1)),
]


def same(found, expected):
    """Compare a stored value with a hand-computed one; a share is given as (non-letters, characters)."""
    if isinstance(expected, tuple):
        expected = expected[0] / expected[1]
    if isinstance(expected, float):
        return math.isnan(found) if math.isnan(expected) else abs(float(found) - expected) < 1e-6
    return type(expected)(found) == expected


def step_entry():
    """The ``length_statistics`` entry of the real pipeline yaml, so the test runs what is committed."""
    with open(os.path.join(PACKAGE_DIR, "conf", "wmt25_jpn-zho.yaml"), encoding="utf-8") as handle:
        return next(step for step in yaml.safe_load(handle)["steps"] if step["name"] == "length_statistics")


def test_functions_on_made_up_text():
    assert step_module.numbers_of("2024年に1,000人、3.5キロ、12") == ["2024", "1000", "35", "12"]
    assert step_module.numbers_of("1, 2. 3") == ["1", "2", "3"]  # a separator counts only between digits
    assert step_module.numbers_of("١٢٣ と 三") == ["123"]  # digits of another script are written 0 to 9; kanji is not parsed
    assert step_module.numbers_of("番号なし") == []
    assert step_module.bracket_count("(a)[b]{c}【d】〔e〕") == 10
    assert step_module.bracket_count("「a」『b』《c》<d>") == 0
    assert step_module.longest_repeated_run("aabbbbcc") == 4 and step_module.longest_repeated_run("abc") == 1
    assert step_module.longest_repeated_run("") == 0 and step_module.longest_repeated_run("。。\n\n\n") == 3
    assert step_module.non_letter_share("ab1!") == 0.5 and step_module.non_letter_share("かな 漢字") == 0.0
    assert math.isnan(step_module.non_letter_share("")) and math.isnan(step_module.non_letter_share(" \u3000"))
    assert step_module.is_empty("") and step_module.is_empty(" \u3000\t") and not step_module.is_empty(" a ")


def test_every_column_of_every_case():
    pipeline = made_up_pipeline_from_pairs([(source, target) for source, target, _ in CASES], [step_entry()], shard_size=4)
    compute_step(pipeline, "length_statistics")
    columns = sorted(CASES[0][2])
    table = store.load_table(pipeline, [f"length_statistics.{name}" for name in columns])
    assert len(table) == len(CASES) and table.line.tolist() == list(range(1, len(CASES) + 1))
    assert sorted(step_module.LengthStatisticsStep.columns) == columns  # every declared column is checked below
    for position, (source, target, expected) in enumerate(CASES):
        for name in columns:
            found = table.columns[f"length_statistics.{name}"][position]
            assert same(found, expected[name]), f"line {position + 1}, {name}: found {found}, expected {expected[name]}"
    # The stored types are the declared ones.
    assert table.columns["length_statistics.source_characters"].dtype == "int32"
    assert table.columns["length_statistics.length_ratio"].dtype == "float32"
    assert table.columns["length_statistics.numbers_match"].dtype == bool


def test_basic_filter_drops_empty_and_identical_rows():
    pipeline = made_up_pipeline_from_pairs([(source, target) for source, target, _ in CASES], [step_entry()], shard_size=4)
    compute_step(pipeline, "length_statistics")
    summary = filtering.run_filter(pipeline, "length_statistics", "basic")
    kept = rows.split_row_keys(rows.read_row_list(summary.row_list_path))[1].tolist()
    # Of the 18 lines, 11 and 12 have an empty side and 13 is the same string twice.
    assert kept == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18] and summary.rows_kept == 15 and summary.rows_in == 18
    report = os.path.join(store.WorkFolder(pipeline.work_folder).filter_report_dir("length_statistics", "basic"), "report.html")
    assert os.path.isfile(report)

    # A relative rule for outliers, as in the README: drop the 20 % longest sources of the rows 'basic' keeps.
    # Their source lengths are 7 15 5 8 3 5 13 8 3 10 10 2 3 2 1; 20 % of 15 rows is 3 rows, so the threshold
    # is the fourth longest, 10. Lengths up to 10 are kept: the two rows of length 10 tie with the threshold and
    # stay, so only 15 and 13 (lines 2 and 7) are dropped.
    def add_filter(raw):
        raw["steps"][0]["filters"]["not_longest"] = {
            "input": "length_statistics/basic", "keep": [{"column": "source_characters", "drop_top_fraction": 0.2}],
        }

    from dataset_preprocessing.core.testing_support import reload_with

    with_rule = reload_with(pipeline, add_filter)
    summary = filtering.run_filter(with_rule, "length_statistics", "not_longest", write_report=False)
    kept = rows.split_row_keys(rows.read_row_list(summary.row_list_path))[1].tolist()
    assert kept == [1, 3, 4, 5, 6, 8, 9, 10, 14, 15, 16, 17, 18]
    record = filtering.read_filter_record(store.WorkFolder(with_rule.work_folder), "length_statistics", "not_longest")
    assert record["resolved"][0]["resolved"] == {"operator": "at_most", "value": 10}


def test_a_ratio_filter_drops_rows_without_a_ratio_only_when_told():
    # length_ratio has no value for a row with an empty side (it is NaN): such a row fails any numeric condition.
    pairs = [("あいうえ", "一二"), ("", "一二"), ("あ", "一二三四五")]  # ratios 2.0, none, 0.2
    entry = step_entry()
    entry["filters"]["ratio"] = {"input": "all", "keep": [{"column": "length_ratio", "at_least": 0.5}, {"column": "length_ratio", "at_most": 3}]}
    pipeline = made_up_pipeline_from_pairs(pairs, [entry])
    compute_step(pipeline, "length_statistics")
    summary = filtering.run_filter(pipeline, "length_statistics", "ratio", write_report=False)
    assert rows.split_row_keys(rows.read_row_list(summary.row_list_path))[1].tolist() == [1]


if __name__ == "__main__":
    run_tests(globals())
