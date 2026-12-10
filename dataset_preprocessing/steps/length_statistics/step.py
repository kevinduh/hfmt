"""Lengths, the length ratio, empty and identical sides, and junk-rule columns
(features/17_dataset_preprocessing, plan §4; evidence 3.1).

Lengths are counted in characters, on the text as it is. The junk-rule columns find rows that are
not sentences (lists of numbers, markup, repeated characters). They are computed on a Unicode NFKC
copy of each side, which turns full-width digits, brackets and punctuation into the ordinary ones.

The step needs no model and runs in the shared CPU environment. Its filters are the default ones
(conditions on columns); see README.md for the columns and their limits.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, List, Sequence

from dataset_preprocessing.core.step import Column, ShardRows, Step

STEP_SETTINGS = {}
FILTER_SETTINGS = {}
FINGERPRINT_SETTINGS = []

BRACKETS = "()[]{}【】〔〕"  # after NFKC, which turns （）［］｛｝ into the first six; 「」『』 are quotation marks
_BRACKET = re.compile("[" + re.escape(BRACKETS) + "]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")  # digits, with separators only between digits: 1,000 and 3.5 are one number each
_RUN = re.compile(r"(.)\1*", re.DOTALL)
NOT_A_NUMBER = float("nan")


def is_empty(text: str) -> bool:
    """Whether a side has no text: no characters at all, or whitespace only."""
    return not text.strip()


def non_letter_share(normalised: str) -> float:
    """The share of a side's characters, whitespace aside, that are not letters. NaN for an empty side.

    Letters are the Unicode letter categories, which include kana and Han characters, plus combining
    marks (a mark belongs to the letter before it). Digits, punctuation and symbols are not letters.
    """
    counted = letters = 0
    for character in normalised:
        if character.isspace():
            continue
        counted += 1
        if character.isalpha() or unicodedata.category(character)[0] == "M":
            letters += 1
    return (counted - letters) / counted if counted else NOT_A_NUMBER


def numbers_of(normalised: str) -> List[str]:
    """The numbers in a side, each as its digits alone: ``1,000`` and ``1000`` both give ``1000``.

    Digits of any script count and are written as 0 to 9. Numbers written in kanji (三) are not
    found: the same characters are ordinary words.
    """
    return [
        "".join(str(unicodedata.digit(character)) for character in number if character.isdecimal())
        for number in _NUMBER.findall(normalised)
    ]


def bracket_count(normalised: str) -> int:
    """How many bracket characters a side has, opening and closing, of any of the kinds in ``BRACKETS``."""
    return len(_BRACKET.findall(normalised))


def longest_repeated_run(normalised: str) -> int:
    """The length of the longest run of one character repeated; 0 for a side without characters."""
    return max((match.end() - match.start() for match in _RUN.finditer(normalised)), default=0)


class LengthStatisticsStep(Step):
    """Lengths in characters, the ratio, empty and identical sides, and the junk-rule columns."""

    columns = {
        "source_characters": Column("int32", "characters in the source, on the text as it is"),
        "target_characters": Column("int32", "characters in the target, on the text as it is"),
        "length_ratio": Column("float32", "source characters divided by target characters; no value when a side is empty"),
        "source_equals_target": Column("bool", "the two sides are the same string"),
        "has_empty_side": Column("bool", "a side has no characters, or whitespace only"),
        "source_non_letter_share": Column("float32", "share of the source's characters, whitespace aside, that are not letters"),
        "target_non_letter_share": Column("float32", "share of the target's characters, whitespace aside, that are not letters"),
        "numbers_match": Column("bool", "the two sides hold the same numbers, in any order (digits only; kanji numbers are not parsed)"),
        "brackets_match": Column("bool", "the two sides hold the same number of brackets ()[]{}【】〔〕"),
        "source_longest_repeated_run": Column("int32", "the longest run of one character repeated in the source"),
        "target_longest_repeated_run": Column("int32", "the longest run of one character repeated in the target"),
    }

    def compute(self, rows: ShardRows) -> Dict[str, Sequence]:
        values: Dict[str, list] = {name: [] for name in self.columns}
        for source, target in zip(rows.source, rows.target):
            empty = is_empty(source) or is_empty(target)
            normalised_source = unicodedata.normalize("NFKC", source)
            normalised_target = unicodedata.normalize("NFKC", target)
            values["source_characters"].append(len(source))
            values["target_characters"].append(len(target))
            values["length_ratio"].append(NOT_A_NUMBER if empty else len(source) / len(target))
            values["source_equals_target"].append(source == target)
            values["has_empty_side"].append(empty)
            values["source_non_letter_share"].append(non_letter_share(normalised_source))
            values["target_non_letter_share"].append(non_letter_share(normalised_target))
            values["numbers_match"].append(Counter(numbers_of(normalised_source)) == Counter(numbers_of(normalised_target)))
            values["brackets_match"].append(bracket_count(normalised_source) == bracket_count(normalised_target))
            values["source_longest_repeated_run"].append(longest_repeated_run(normalised_source))
            values["target_longest_repeated_run"].append(longest_repeated_run(normalised_target))
        return values
