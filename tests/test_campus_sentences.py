import csv
import os
import re

from evaluation.normalizer import normalize_nospace

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "eval", "campus_sentences.tsv")


def rows():
    with open(PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def test_ids_and_texts_are_unique():
    rs = rows()
    assert len({r["id"] for r in rs}) == len(rs)
    assert len({normalize_nospace(r["text"]) for r in rs}) == len(rs)


def test_text_has_no_digits_or_latin():
    # same rule as select_subset.py: the reference is written the way it is spoken
    for r in rows():
        assert not re.search(r"[0-9A-Za-z]", r["text"]), r["id"]


def test_terms_occur_in_text():
    for r in rows():
        text = normalize_nospace(r["text"])
        terms = r["terms"].split("|")
        assert terms and all(terms), r["id"]
        for t in terms:
            assert normalize_nospace(t) in text, (r["id"], t)


def test_spoken_numbers_match_digit_output():
    # a recognizer that writes digits must normalize to the Hangul reference
    assert normalize_nospace("평점 평균이 삼 점 오를") == normalize_nospace("평점 평균이 3.5를")
    assert normalize_nospace("사 점 영 이상") == normalize_nospace("4.0 이상")
    assert normalize_nospace("백삼십 학점") == normalize_nospace("130학점")
    assert normalize_nospace("일 학년 때") == normalize_nospace("1학년 때")
