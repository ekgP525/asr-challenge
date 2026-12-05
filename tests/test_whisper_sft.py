"""Pure helpers of the Whisper fine-tuning script (no torch, no model)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from whisper_sft import clip_labels, epoch_batches, lr_factor, pad_labels, target_text  # noqa: E402


def test_target_text_drops_the_qwen_prefix():
    assert target_text("language Korean<asr_text>오늘 날씨가 좋다") == "오늘 날씨가 좋다"
    assert target_text("language Korean<asr_text>") == ""            # truncated pair with nothing audible yet
    assert target_text("plain reference") == "plain reference"


def test_clip_labels_keeps_eos_at_the_end():
    assert clip_labels([1, 2, 3], eos=9, max_len=5) == [1, 2, 3]
    assert clip_labels([1, 2, 3, 4, 5, 9], eos=9, max_len=4) == [1, 2, 3, 9]


def test_pad_labels_drops_the_start_token_and_pads_with_ignore():
    rows = [[50258, 7, 8, 9], [50258, 7]]
    assert pad_labels(rows, start_id=50258) == [[7, 8, 9], [7, -100, -100]]


def test_pad_labels_keeps_rows_that_do_not_all_begin_with_the_start_token():
    assert pad_labels([[7, 8], [50258]], start_id=50258) == [[7, 8], [50258, -100]]


def test_lr_factor_warms_up_then_decays_to_zero():
    assert lr_factor(0, 100, 10) == 0.1
    assert lr_factor(9, 100, 10) == 1.0
    assert lr_factor(10, 100, 10) == 1.0
    assert lr_factor(55, 100, 10) == 0.5
    assert lr_factor(100, 100, 10) == 0.0
    assert lr_factor(0, 3, 0) == 1.0                                 # no warm-up on a tiny run


def test_epoch_batches_are_reproducible_and_cover_every_row_once():
    a, b = epoch_batches(10, 4, seed=0, epoch=1), epoch_batches(10, 4, seed=0, epoch=1)
    assert a == b                                                    # what --resume relies on
    assert sorted(i for batch in a for i in batch) == list(range(10))
    assert [len(x) for x in a] == [4, 4, 2]
    assert a != epoch_batches(10, 4, seed=0, epoch=0)
