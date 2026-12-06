"""Streaming glue of participants/asr_models.py, with stand-in models (no weights, no Transformers)."""
import numpy as np

from evaluation.stream_factor import factor
from participants.asr_models import FasterWhisper, _ChunkedGenerate


class _Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


class _Processor:
    tokenizer = _Tokenizer()


class _Inputs:
    def __init__(self, x):
        self.input_features = x


class _Model:
    """generate() as Transformers drives it: pull a chunk, emit one token for it, pull the next."""

    def __init__(self):
        self.seen = []

    def generate(self, input_features, streamer, **kwargs):
        assert kwargs == {"flag": 1}
        for x in input_features:
            if isinstance(x, str):
                raise ValueError(x)
            self.seen.append(x)
            streamer.put(np.array([len(x)]))
        streamer.end()


class _Fake(_ChunkedGenerate):
    """First chunk 300 samples, then 200-sample chunks that overlap the previous one by 50."""

    def __init__(self, tail_pad=0, fail=False):
        self.processor, self.model, self.tail_pad, self.fail = _Processor(), _Model(), tail_pad, fail
        self._setup({})

    def _span(self, k):
        return (0, 300) if k == 0 else (300 + (k - 1) * 150 - 50, 300 + k * 150)

    def _inputs(self, audio, first):
        if self.fail and not first:
            return _Inputs("boom")      # makes the stand-in model raise inside the worker
        return _Inputs(np.array(audio))

    def _begin(self, inputs):
        return inputs.input_features, {"flag": 1}


def test_push_hands_over_each_completed_chunk_and_waits_for_it():
    s = _Fake()
    audio = np.arange(1000, dtype=np.float32)
    assert s.push(audio[:250], 16000) is None           # first chunk not complete yet
    assert s.push(audio[250:500], 16000) == "300 200"   # chunks 0 and 1 are done when push returns
    assert len(s.model.seen) == 2
    np.testing.assert_array_equal(s.model.seen[1], audio[250:450])
    assert s.text == "300 200"


def test_finalize_pads_the_last_chunk_and_ends_generate():
    s = _Fake()
    audio = np.arange(1, 501, dtype=np.float32)
    s.push(audio, 16000)
    assert s.finalize() == "300 200 200"                # samples 450..499 need chunk 2 (400..600)
    np.testing.assert_array_equal(s.model.seen[2], np.concatenate([audio[400:], np.zeros(100, np.float32)]))
    assert s._thread is None
    s.reset()
    s.push(audio[:100], 16000)
    assert s.finalize() == "300"                        # shorter than the first chunk: padded to it


def test_tail_padding_is_fed_before_the_end():
    s = _Fake(tail_pad=200)
    s.push(np.ones(450, dtype=np.float32), 16000)
    s.finalize()
    assert len(s.model.seen) == 4                       # 450 + 200 = 650 samples -> chunks up to 750
    assert not s.model.seen[3][50:].any()


def test_reset_closes_a_session_that_was_not_finalized():
    s = _Fake()
    s.push(np.ones(300, dtype=np.float32), 16000)
    worker = s._thread
    s.reset()
    assert not worker.is_alive() and s.text == ""
    s.push(np.ones(300, dtype=np.float32), 16000)
    assert s.finalize() == "300"


def test_error_in_generate_is_raised_in_the_caller():
    s = _Fake(fail=True)
    try:
        s.push(np.ones(600, dtype=np.float32), 16000)
    except RuntimeError as e:
        assert "generate failed" in str(e)
    else:
        raise AssertionError("no error")


def test_generate_ending_by_itself_does_not_block_later_pushes():
    s = _Fake()
    s.model.generate = lambda input_features, streamer, **kw: streamer.put(np.array([7]))   # stops at once
    s.push(np.ones(900, dtype=np.float32), 16000)
    assert s.finalize() == "7"


def test_chunked_whisper_redecodes_the_buffer():
    w = FasterWhisper.__new__(FasterWhisper)            # no model: _decode is replaced
    w.every, w.guard = 16000, (lambda t: t)
    calls = []
    w._decode = lambda audio: calls.append(len(audio)) or f"n{len(audio)}"
    w.reset()
    half = np.zeros(8000, dtype=np.float32)
    assert w.push(half, 16000) is None
    assert w.push(half, 16000) == "n16000"
    assert w.push(half, 16000) == "n16000"              # 0.5 s since the last decode: no new pass
    assert w.finalize() == "n24000" and calls == [16000, 24000]


def test_chunked_whisper_reuses_the_partial_that_heard_the_whole_utterance():
    def run(silence, tail):
        w = FasterWhisper.__new__(FasterWhisper)
        w.every, w.guard, w.reuse = 8000, (lambda t: t), 1600         # 100 ms of silence must have been heard
        calls = []
        w._decode = lambda audio: calls.append(len(audio)) or f"n{len(audio)}"
        w.reset()
        w.push(np.zeros(8000, dtype=np.float32), 16000)               # partial pass at 8000
        w.push(np.zeros(tail, dtype=np.float32), 16000)               # up to the endpoint: no new pass
        w.trailing_silence = silence
        return w.finalize(), calls
    assert run(8000, 4000) == ("n8000", [8000])                       # 4000 of 8000 silent samples were heard
    assert run(5000, 4000) == ("n12000", [8000, 12000])               # only 1000 heard: final pass
    assert run(None, 4000) == ("n12000", [8000, 12000])               # endpointer gave no hint
    w = FasterWhisper.__new__(FasterWhisper)                          # nothing decoded yet: final pass
    w.every, w.guard, w.reuse = 16000, (lambda t: t), 0
    w._decode = lambda audio: "x"
    w.reset(); w.push(np.zeros(4000, dtype=np.float32), 16000); w.trailing_silence = 99999
    assert w.finalize() == "x"


def test_batch_to_stream_factor():
    res = lambda v: {"cond": {c: {"cer": x} for c, x in zip(["clean", "snr20", "snr10", "snr5", "snr0"], v)}}
    f = factor(res([11, 12, 14, 20, 30]), res([10, 10, 10, 20, 20]))
    assert f["clean"] == 1.1 and f["snr0"] == 1.5 and f["noisy"] == round(76 / 60, 3)
