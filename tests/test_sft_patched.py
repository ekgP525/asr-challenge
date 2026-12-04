"""Label masking of the corrected SFT collator (pure logic, no torch)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from sft_patched import mask_len  # noqa: E402


def test_right_padding_masks_exactly_the_prompt():
    am = [1, 1, 1, 1, 1, 1, 0, 0]          # 6 real tokens, 2 pads on the right
    assert mask_len(am, 4) == 4             # prompt = first 4 tokens


def test_left_padding_skips_pads_then_the_prompt():
    am = [0, 0, 1, 1, 1, 1, 1, 1]          # 2 pads on the left (the official collator gets this wrong)
    assert mask_len(am, 4) == 6             # pads + prompt


def test_no_padding_and_bounds():
    assert mask_len([1, 1, 1], 3) == 3
    assert mask_len([1, 1, 1], 5) == 3      # never beyond the row
    assert mask_len([0, 0, 0], 2) == 3      # all pad: everything masked
