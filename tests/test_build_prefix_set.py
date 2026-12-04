"""Truncated-audio pair construction (pure helpers, no GPU)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scripts"))
from build_prefix_set import CHUNK_S, choose_cuts, plausible, prefix_text, token_end_offsets  # noqa: E402

TEXT = "이제 과학적 데이터가 거대한 규모의, 이 탄소 경제는 보여줍니다."
TOKENS = ["이제", "과학적", "데이터", "가", "거대한", "규모의", "이", "탄소", "경제는", "보여줍니다"]   # aligner style


def test_token_offsets_skip_spaces_punctuation_and_split_eojeols():
    ends = token_end_offsets(TEXT, TOKENS)
    assert ends is not None and len(ends) == len(TOKENS)
    assert TEXT[:ends[2]] == "이제 과학적 데이터"          # eojeol split by the aligner
    assert TEXT[:ends[3]] == "이제 과학적 데이터가"
    assert TEXT[:ends[5]] == "이제 과학적 데이터가 거대한 규모의"
    assert token_end_offsets(TEXT, ["이제", "없는단어"]) is None


def test_prefix_text_uses_words_that_ended_before_the_cut():
    ends = token_end_offsets(TEXT, TOKENS)
    word_ends = [0.4, 0.9, 1.3, 1.4, 1.9, 2.4, 2.6, 3.0, 3.5, 4.2]
    assert prefix_text(TEXT, ends, word_ends, cut_t=0.3, margin=0.1) == ""
    assert prefix_text(TEXT, ends, word_ends, cut_t=1.5, margin=0.1) == "이제 과학적 데이터가"
    assert prefix_text(TEXT, ends, word_ends, cut_t=2.5, margin=0.1) == "이제 과학적 데이터가 거대한 규모의"  # comma dropped
    assert prefix_text(TEXT, ends, word_ends, cut_t=2.45, margin=0.1) == "이제 과학적 데이터가 거대한"
    assert prefix_text(TEXT, ends, word_ends, cut_t=9.0, margin=0.1) == TEXT                # all words -> full text


def test_choose_cuts_are_whole_chunks_inside_the_speech():
    rng = random.Random(1)
    cuts = choose_cuts(speech_start=0.5, speech_end=4.0, rng=rng, n=50, duration=5.0)
    assert len(cuts) == 50
    for start, cut in cuts:
        assert 0.1 - 1e-9 <= start <= 0.5 + 1e-9                 # VAD start jitter before the onset
        k = (cut - start) / CHUNK_S
        assert abs(k - round(k)) < 1e-6 and round(k) >= 1
        assert cut < 4.0 - 0.15 + 1e-9                            # truncated strictly inside the speech
    assert choose_cuts(0.3, 0.6, rng, 3, 1.5) == []               # too short to truncate (0.3 s of speech)


def test_plausible_rejects_out_of_range_or_backwards():
    good = [["이제", 0.5, 0.9], ["과학적", 0.9, 1.4]]
    assert plausible(good, 0.4, 1.6)
    assert not plausible([["이제", 0.5, 0.9], ["과학적", 0.3, 1.4]], 0.4, 1.6)     # backwards
    assert not plausible([["이제", 0.5, 3.0]], 0.4, 1.6)                           # ends after the speech
    assert not plausible([], 0.4, 1.6)
