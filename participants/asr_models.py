"""Recognizers other than Qwen3-ASR, wrapped for the simulator.

A config selects one with an "asr" entry, the same convention as "endpointer":

    "model": "deepdml/faster-whisper-large-v3-turbo-ct2", "mode": "offline",
    "asr": {"module": "participants.asr_models", "class": "FasterWhisper", "params": {"beam_size": 1}}

The class is built as cls(cfg) with the whole system config (cfg["model"], cfg["asr"]["params"],
cfg["postprocess"]) and implements the interface of cfg["mode"] (evaluation/stream_sim.py).

FasterWhisper     offline or chunked. Whisper large-v3-turbo through CTranslate2 (MIT). Encoder-decoder; pads
                  every input to 30 s, so its cost does not shrink for short utterances. Offline: the
                  endpointer decides the end, the segment is transcribed in one call, and that call is the
                  tail of the latency. Chunked ("mode": "streaming"): an offline model made to stream by
                  transcribing everything heard so far again every `decode_every_sec`; the final text is one
                  more pass over the whole segment. That last pass is the latency tail (W4 on the L4: median
                  0.24 s, p90 0.40 s). `reuse_partial_ms` (W6) skips it when the latest partial pass already
                  heard the whole utterance: the endpointer reports how much silence preceded the endpoint
                  (`trailing_silence`), and if at least `reuse_partial_ms` of it was inside the audio of the
                  latest partial pass, that partial is the final text.
VoxtralRealtime   streaming. mistralai/Voxtral-Mini-4B-Realtime-2602 (Apache-2.0, 13 languages incl.
                  Korean, language detected by the model). Causal audio encoder + 3.4B LLM that emits one
                  token per 80 ms of audio, `transcription delay` (480 ms by default) behind the input.
NemotronStreaming streaming. nvidia/nemotron-3.5-asr-streaming-0.6b (OpenMDW-1.1, 40 locales, prompted
                  with "ko-KR"). Cache-aware FastConformer + RNN-T; `num_lookahead_tokens` 0/1/6/13 sets
                  the chunk it decodes at (80/160/560/1120 ms).

The two streaming models run through Transformers (Voxtral >= 5.2, Nemotron >= 5.13; Python >= 3.10),
whose streaming API is `model.generate(input_features=<generator of mel chunks>, streamer=...)`: generate
runs in a worker thread and pulls the next chunk when it has finished the previous one. `_ChunkedGenerate`
turns that into push()/finalize(): push() hands over every model chunk the audio so far completes and
returns when the model asks for the next one, so the time the simulator charges to a push is the time the
model spent on it. qwen-asr pins Transformers 4.x, so these two need their own environment (README).

`device` defaults to "auto": CUDA when available, otherwise CPU (for local checks only; results are
measured on the L4).

Both streaming models also have transcribe() (one pass over the whole segment, "mode": "offline"): the
same weights without streaming, the denominator of the batch-to-stream factor (evaluation/stream_factor.py).
"""
from __future__ import annotations

from typing import Optional

from evaluation.postprocess import collapse_repeats


def _params(cfg: dict) -> dict:
    return cfg.get("asr", {}).get("params", {})


def _device(p: dict) -> str:
    dev = p.get("device", "auto")
    if dev != "auto":
        return dev
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _guard(cfg: dict):
    return collapse_repeats if cfg.get("postprocess", {}).get("collapse_repeats") else (lambda t: t)


class FasterWhisper:
    reuse = None                    # samples of trailing silence the latest partial pass must have heard

    def __init__(self, cfg: dict):
        from faster_whisper import WhisperModel

        p = _params(cfg)
        dev = _device(p)
        self.model = WhisperModel(cfg["model"], device=dev,
                                  compute_type=p.get("compute_type", "float16" if dev == "cuda" else "int8"))
        self.beam = int(p.get("beam_size", 1))
        self.every = int(16000 * float(p.get("decode_every_sec", 1.0)))
        if p.get("reuse_partial_ms") is not None:
            self.reuse = int(16000 * float(p["reuse_partial_ms"]) / 1000)
        self.guard = _guard(cfg)
        self.reset()

    def _decode(self, audio) -> str:
        segments, _ = self.model.transcribe(audio, language="ko", beam_size=self.beam, without_timestamps=True,
                                            condition_on_previous_text=False, vad_filter=False)
        return "".join(s.text for s in segments).strip()

    def transcribe(self, audio, sample_rate: int) -> str:
        assert sample_rate == 16000
        return self.guard(self._decode(audio))

    # chunked streaming: re-transcribe the growing buffer
    def reset(self) -> None:
        import numpy as np

        self._audio = np.zeros(0, dtype=np.float32)
        self._decoded = 0           # buffer length at the last partial decode
        self.text = ""              # latest partial transcript (read by text-aware endpointers)
        self.trailing_silence = None  # samples of silence before the endpoint (set by the endpointer)

    def push(self, chunk, sample_rate: int) -> Optional[str]:
        import numpy as np

        assert sample_rate == 16000
        self._audio = np.concatenate([self._audio, np.asarray(chunk, dtype=np.float32)])
        if len(self._audio) - self._decoded >= self.every:
            self.text = self._decode(self._audio)
            self._decoded = len(self._audio)
        return self.text or None

    def finalize(self) -> str:
        if self.reuse is not None and self._decoded and self.trailing_silence is not None:
            unheard = len(self._audio) - self._decoded          # audio after the latest partial pass
            if self.trailing_silence - unheard >= self.reuse:   # all of it is silence: nothing new to hear
                self.text = self.guard(self.text)
                return self.text
        self.text = self.guard(self._decode(self._audio)) if len(self._audio) else ""
        return self.text


class _ChunkedGenerate:
    """push()/finalize() on top of generate(input_features=<generator>). Subclasses load the model and define
    the chunk grid (`_span`), the processor call (`_inputs`) and the generate arguments (`_begin`)."""

    tail_pad = 0        # zeros appended at finalize before the last chunk is completed (samples)

    def _setup(self, cfg: dict) -> None:
        self.guard = _guard(cfg)
        self._thread = None
        self.reset()

    # -- per model ---------------------------------------------------------- #
    def _span(self, k: int):
        """Sample range [a, b) of model chunk k."""
        raise NotImplementedError

    def _inputs(self, audio, first: bool):
        """Processor output for one chunk, on the model's device."""
        raise NotImplementedError

    def _begin(self, inputs) -> tuple:
        """(first mel chunk, generate kwargs) from the first chunk's processor output."""
        raise NotImplementedError

    def _features(self, k: int, n: int) -> list:
        """Mel chunks k .. k+n-1 (k >= 1). A subclass may compute them in one processor call."""
        return [self._inputs(self._audio[slice(*self._span(j))], False).input_features for j in range(k, k + n)]

    # -- worker ------------------------------------------------------------- #
    def _chunks(self):
        first = True
        while True:
            if not first:
                self._idle.set()        # generate came back for more: everything handed over is done
            first = False
            batch = self._q.get()
            if batch is None:
                return
            yield from batch

    def _run(self, kwargs) -> None:
        try:
            self.model.generate(**kwargs)
        except BaseException as e:      # surfaced in the caller's thread by _wait()
            self._error = e
        finally:
            self._idle.set()

    def put(self, value) -> None:       # streamer interface: token ids as generate produces them
        self._ids.extend(value.reshape(-1).tolist())

    def end(self) -> None:
        pass

    def _wait(self) -> None:
        # generate may also end by itself (the model emitted EOS): later chunks are then dropped, not waited on
        while not self._idle.wait(0.05) and self._thread.is_alive():
            pass
        if self._error is not None:
            raise RuntimeError(f"{type(self).__name__}: generate failed") from self._error

    def _give(self, n: int) -> None:
        """Hand the next n model chunks to generate and wait until it has consumed them."""
        import threading

        if n and self._thread is None:
            self._idle.clear()
            feats, kwargs = self._begin(self._inputs(self._audio[slice(*self._span(0))], True))
            self._q.put([feats])
            kwargs = {**kwargs, "input_features": self._chunks(), "streamer": self}
            self._thread = threading.Thread(target=self._run, args=(kwargs,), daemon=True)
            self._thread.start()
            self._k, n = 1, n - 1
            self._wait()
        if n:
            self._idle.clear()
            self._q.put(self._features(self._k, n))
            self._k += n
            self._wait()

    # -- StreamingSystem ---------------------------------------------------- #
    def reset(self) -> None:
        import queue
        import threading

        import numpy as np

        if self._thread is not None:    # a session that was never finalized
            self._q.put(None)
            self._thread.join()
        self._thread = None
        self._q = queue.Queue()
        self._idle = threading.Event()
        self._error = None
        self._audio = np.zeros(0, dtype=np.float32)
        self._k = 0                     # model chunks handed over
        self._ids = []

    def push(self, chunk, sample_rate: int) -> Optional[str]:
        import numpy as np

        assert sample_rate == 16000
        self._audio = np.concatenate([self._audio, np.asarray(chunk, dtype=np.float32)])
        n = 0
        while self._span(self._k + n)[1] <= len(self._audio):
            n += 1
        self._give(n)
        return self.text or None

    def finalize(self) -> str:
        import numpy as np

        total = len(self._audio) + self.tail_pad
        # zero-pad until every sample (and the tail padding) is inside a chunk the model has seen
        n = 1 if self._k == 0 else 0
        while self._span(self._k + n - 1)[1] < total:
            n += 1
        if n:
            end = self._span(self._k + n - 1)[1]
            self._audio = np.concatenate([self._audio, np.zeros(max(0, end - len(self._audio)), dtype=np.float32)])
            self._give(n)
        self._q.put(None)
        self._thread.join()
        self._thread = None
        if self._error is not None:
            raise RuntimeError(f"{type(self).__name__}: generate failed") from self._error
        return self.guard(self.text)

    @property
    def text(self) -> str:
        """Latest partial transcript (read by text-aware endpointers)."""
        return self.processor.tokenizer.decode(self._ids, skip_special_tokens=True).strip() if self._ids else ""


class VoxtralRealtime(_ChunkedGenerate):
    def __init__(self, cfg: dict):
        import torch
        from transformers import VoxtralRealtimeForConditionalGeneration, VoxtralRealtimeProcessor

        p = _params(cfg)
        dev = _device(p)
        self.processor = pr = VoxtralRealtimeProcessor.from_pretrained(cfg["model"])
        self.model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            cfg["model"], dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
        fe = pr.feature_extractor
        self.hop, self.half_win = fe.hop_length, fe.win_length // 2
        self.first_samples, self.first_frames = pr.num_samples_first_audio_chunk, pr.num_mel_frames_first_audio_chunk
        self.chunk_samples, self.chunk_frames = pr.num_samples_per_audio_chunk, pr.audio_length_per_tok
        # The model card pads the end with `num_right_pad_tokens` of silence so that the text still behind
        # the transcription delay comes out. Here the endpointer has already let >= 500 ms of non-speech
        # through before finalize(), so a config may shorten it (`right_pad_ms`): every padded 80 ms is one
        # more LLM step on the final latency.
        pad_ms = p.get("right_pad_ms")
        self.tail_pad = (pr.num_right_pad_tokens * pr.raw_audio_length_per_tok if pad_ms is None
                         else int(16000 * float(pad_ms) / 1000))
        self._setup(cfg)

    def _span(self, k: int):
        if k == 0:
            return 0, self.first_samples
        a = (self.first_frames + (k - 1) * self.chunk_frames) * self.hop - self.half_win
        return a, a + self.chunk_samples

    def _inputs(self, audio, first: bool):
        x = self.processor(audio, is_streaming=True, is_first_audio_chunk=first, return_tensors="pt")
        return x.to(self.model.device, dtype=self.model.dtype)

    def _features(self, k: int, n: int) -> list:
        # One 80 ms chunk per LLM step: a processor call and a thread hand-over for each costs more than the
        # step can spare on an L4. The chunks are consecutive mel frames and the features are normalized with a
        # fixed maximum, so one STFT over the whole run, split every `chunk_frames`, gives the same tensors.
        fe = self.processor.feature_extractor
        if n == 1 or fe.global_log_mel_max is None:
            return super()._features(k, n)
        a, b = self._span(k)[0], self._span(k + n - 1)[1]
        x = fe(self._audio[a:b], center=False, sampling_rate=16000, padding=True, return_tensors="pt").input_features
        x = x.to(self.model.device, dtype=self.model.dtype)
        return list(x[..., : n * self.chunk_frames].split(self.chunk_frames, dim=-1))

    def _begin(self, inputs) -> tuple:
        return inputs.input_features, {"input_ids": inputs.input_ids, "num_delay_tokens": inputs.num_delay_tokens}

    def transcribe(self, audio, sample_rate: int) -> str:
        assert sample_rate == 16000
        x = self.processor(audio, return_tensors="pt").to(self.model.device, dtype=self.model.dtype)
        out = self.model.generate(**x)
        return self.guard(self.processor.batch_decode(out, skip_special_tokens=True)[0].strip())


class NemotronStreaming(_ChunkedGenerate):
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForRNNT, AutoProcessor

        p = _params(cfg)
        dev = _device(p)
        self.language = p.get("language", "ko-KR")
        self.processor = pr = AutoProcessor.from_pretrained(cfg["model"])
        pr.set_num_lookahead_tokens(int(p.get("num_lookahead_tokens", 6)))
        self.model = AutoModelForRNNT.from_pretrained(
            cfg["model"], dtype=torch.float16 if dev == "cuda" and p.get("half", False) else torch.float32).to(dev).eval()
        fe = pr.feature_extractor
        self.sr, self.hop, self.half_win = fe.sampling_rate, fe.hop_length, fe.n_fft // 2
        self.first_samples, self.first_frames = pr.num_samples_first_audio_chunk, pr.num_mel_frames_first_audio_chunk
        self.chunk_samples, self.chunk_frames = pr.num_samples_per_audio_chunk, pr.num_mel_frames_per_audio_chunk
        self._setup(cfg)

    def _span(self, k: int):
        if k == 0:
            return 0, self.first_samples
        a = (self.first_frames + (k - 1) * self.chunk_frames) * self.hop - self.half_win
        return a, a + self.chunk_samples

    def _inputs(self, audio, first: bool):
        x = self.processor(audio, sampling_rate=self.sr, is_streaming=True, is_first_audio_chunk=first,
                           language=self.language, return_tensors="pt")
        return x.to(self.model.device, dtype=self.model.dtype)

    def _begin(self, inputs) -> tuple:
        kwargs = {k: v for k, v in inputs.items() if k != "input_features"}
        return inputs.input_features[:, : self.first_frames, :], kwargs

    def transcribe(self, audio, sample_rate: int) -> str:
        x = self.processor(audio, sampling_rate=sample_rate, language=self.language, return_tensors="pt")
        x = x.to(self.model.device, dtype=self.model.dtype)
        out = self.model.generate(**x, return_dict_in_generate=True)
        return self.guard(self.processor.decode(out.sequences, skip_special_tokens=True)[0].strip())
