"""Hellcat: SenseVoiceSmall (non-autoregressive CTC) as a chunked streaming recognizer.

SenseVoiceSmall (FunAudioLLM/SenseVoiceSmall) is a 234M-parameter encoder + CTC head: one forward pass over the
whole buffer gives the transcript (greedy CTC), with no autoregressive decoding loop. A pass over a 10 s buffer
costs a few tens of milliseconds, so the recognizer re-transcribes everything heard so far on every 0.5 s chunk and
the pass after the endpoint barely touches the latency budget.

Besides the text, every pass reports how long the recognizer itself has been emitting only CTC blanks at the end of
the buffer (`trailing_blank_sec`, 60 ms frames). That is the recognizer's own view of "the speaker has stopped", and
in babble / crowd noise it is far sharper than the VAD probability; participants/hellcat_endpointer.py uses it.

    "model": "FunAudioLLM/SenseVoiceSmall", "mode": "streaming",
    "asr": {"module": "participants.hellcat_sensevoice", "class": "SenseVoiceStream",
            "params": {"decode_every_sec": 0.5, "language": "ko"}}

A pass is cached by buffer length, so when the endpointer has already run it on exactly the audio the simulator then
pushes (same samples, same length), push()/finalize() reuse it instead of running it again.
"""
from __future__ import annotations

import os
import re
from typing import Optional

from evaluation.postprocess import collapse_repeats

_TAGS = re.compile(r"<\|[^|]*\|>")
_EMOJI = re.compile("[^\u0000-￿]|[☀-➿]")
FRAME_SEC = 0.06            # SenseVoice encoder frame (LFR 6 x 10 ms)
N_QUERY = 4                 # language, event, emotion, text-norm query frames in front of the audio


def clean_text(raw: str) -> str:
    """Drop SenseVoice's language / emotion / event tags (and any emoji), keep the transcript."""
    return re.sub(r"\s+", " ", _EMOJI.sub("", _TAGS.sub("", raw or ""))).strip()


class SenseVoiceStream:
    def __init__(self, cfg: dict):
        import torch
        from funasr import AutoModel

        p = cfg.get("asr", {}).get("params", {})
        dev = p.get("device", "auto")
        if dev == "auto":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        am = AutoModel(model=cfg.get("model", "FunAudioLLM/SenseVoiceSmall"), hub=p.get("hub", "hf"), device=dev,
                       disable_update=True)
        self.model = am.model
        ckpt = p.get("checkpoint")
        if ckpt:                        # fine-tuned weights (Hellcat H4/H5, participants/HELLCAT.md)
            if ckpt.startswith(("http://", "https://")):     # e.g. a GitHub release asset
                cache = os.path.join(os.path.expanduser("~"), ".cache", "hellcat")
                os.makedirs(cache, exist_ok=True)
                local = os.path.join(cache, ckpt.rsplit("/", 1)[-1])
                if not os.path.exists(local):
                    torch.hub.download_url_to_file(ckpt, local)
                ckpt = local
            elif not os.path.exists(ckpt):                  # "<hf repo id>/<file>"
                from huggingface_hub import hf_hub_download
                repo, name = ckpt.rsplit("/", 1)
                ckpt = hf_hub_download(repo, name)
            state = torch.load(ckpt, map_location="cpu")
            self.model.load_state_dict(state)
            self.model.to(dev)
        self.model.eval()
        self.tok = am.kwargs["tokenizer"]
        self.frontend = am.kwargs["frontend"]
        self.dev = dev
        m = self.model
        with torch.inference_mode():
            lang = m.lid_dict.get(p.get("language", "ko"), 0)
            norm = m.textnorm_dict["withitn" if p.get("use_itn") else "woitn"]
            self._lq = m.embed(torch.LongTensor([[lang]]).to(dev))
            self._eq = m.embed(torch.LongTensor([[1, 2]]).to(dev))
            self._tq = m.embed(torch.LongTensor([[norm]]).to(dev))
        self.every = int(16000 * float(p.get("decode_every_sec", 0.5)))
        # skip the pass after the endpoint when the latest cached pass already heard >= reuse_partial_ms of the
        # silence that ended the utterance (same idea as asr_models.FasterWhisper / W6)
        self.reuse = None if p.get("reuse_partial_ms") is None else int(16000 * float(p["reuse_partial_ms"]) / 1000)
        self.guard = collapse_repeats if cfg.get("postprocess", {}).get("collapse_repeats") else (lambda t: t)
        self.reset()

    # ------------------------------------------------------------------ one pass
    def _pass(self, audio):
        """(text, trailing_blank_sec) of one greedy CTC pass over `audio` (float32, 16 kHz)."""
        import torch
        from funasr.utils.load_utils import extract_fbank

        if len(audio) < 1600:           # < 0.1 s: nothing to recognize
            return "", len(audio) / 16000
        m = self.model
        with torch.inference_mode():
            x, n = extract_fbank([torch.from_numpy(audio)], data_type="sound", frontend=self.frontend)
            x, n = x.to(self.dev), n.to(self.dev)
            x = torch.cat((self._lq, self._eq, self._tq, x), dim=1)
            enc, lens = m.encoder(x, n + N_QUERY)
            if isinstance(enc, tuple):
                enc = enc[0]
            ids = m.ctc.log_softmax(enc)[0, : int(lens[0])].argmax(-1)
            speech = ids[N_QUERY:]
            nonblank = (speech != m.blank_id).nonzero()
            trailing = (len(speech) - 1 - int(nonblank[-1])) if len(nonblank) else len(speech)
            seq = torch.unique_consecutive(ids)
            text = clean_text(self.tok.decode(seq[seq != m.blank_id].tolist()))
        return text, trailing * FRAME_SEC

    def run(self, audio) -> tuple:
        """Cached pass over the given buffer (keyed by its length: the buffer only ever grows)."""
        if self._cache is None or self._cache[0] != len(audio):
            self._cache = (len(audio),) + self._pass(audio)
        return self._cache[1], self._cache[2]

    # ------------------------------------------------------------------ OfflineSystem
    def transcribe(self, audio, sample_rate: int) -> str:
        import numpy as np

        assert sample_rate == 16000
        return self.guard(self._pass(np.asarray(audio, dtype=np.float32))[0])

    # ------------------------------------------------------------------ StreamingSystem
    def reset(self) -> None:
        import numpy as np

        self._audio = np.zeros(0, dtype=np.float32)
        self._decoded = 0
        self._cache = None
        self.text = ""
        self.trailing_blank_sec = None
        self.trailing_silence = None

    def push(self, chunk, sample_rate: int) -> Optional[str]:
        import numpy as np

        assert sample_rate == 16000
        self._audio = np.concatenate([self._audio, np.asarray(chunk, dtype=np.float32)])
        if len(self._audio) - self._decoded >= self.every:
            self.text, self.trailing_blank_sec = self.run(self._audio)
            self._decoded = len(self._audio)
        return self.text or None

    def finalize(self) -> str:
        if (self.reuse is not None and self._cache is not None and self.trailing_silence is not None
                and self._cache[0] < len(self._audio)):
            unheard = len(self._audio) - self._cache[0]
            if self.trailing_silence - unheard >= self.reuse:
                self.text = self.guard(self._cache[1])
                return self.text
        if len(self._audio) and self._decoded < len(self._audio):
            self.text, self.trailing_blank_sec = self.run(self._audio)
            self._decoded = len(self._audio)
        self.text = self.guard(self.text)
        return self.text
