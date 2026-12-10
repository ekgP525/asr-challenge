"""Endpointer that asks a learned end-of-turn classifier how long to wait (participant systems E*).

Same VAD state machine as `adaptive_silero.AdaptiveSileroEndpointer` (start at 0.5, end thresholds
0.8 / 0.65). The difference is the silence duration required before ending. S1 picks it from the ASR's
partial transcript (sentence-final ending -> 500 ms, otherwise 700-900 ms), which is late when the partial
lags and blind when the ending is not in its list. Here, once a silence stretch has lasted `probe_ms`, the
classifier (`eot_model.EotScorer`) scores the last 3 s of audio:

    p >= end_threshold   -> end after `end_ms` of silence (the speaker has finished)
    p <= hold_threshold  -> wait `hold_ms` (a pause inside the sentence, or a weak ending lost in noise)
    otherwise            -> the S1 text rule (`min_silence_ms` / `min_silence_incomplete_ms`)

With `reprobe_ms` the stretch is scored again every that many ms while it lasts, and the latest score
decides. The classifier sees only audio that has already arrived (up to the current VAD window), and its
compute time is charged to the latency clock like the VAD's.

Config example:
    "endpointer": {"type": "custom", "module": "participants.eot_endpointer", "class": "EotEndpointer",
                   "params": {"model": "participants/eot_v1.pt", "probe_ms": 250, "reprobe_ms": 150,
                              "end_threshold": 0.9, "hold_threshold": 0.3, "end_ms": 300, "hold_ms": 1200,
                              "min_silence_ms": 500, "min_silence_incomplete_ms": 800, "use_text": true}}
"""
from __future__ import annotations

import os

from participants.adaptive_silero import AdaptiveSileroEndpointer
from participants.eot_model import CTX, EotScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class EotEndpointer(AdaptiveSileroEndpointer):
    def __init__(self, cfg: dict, params: dict | None = None, system=None):
        super().__init__(cfg, params, system)
        p = params or {}
        path = p["model"]
        if not os.path.isabs(path) and not os.path.exists(path):
            path = os.path.join(ROOT, path)
        self.scorer = EotScorer(path, threads=int(p.get("threads", 1)))
        ms = lambda k, d: self.sr * float(p.get(k, d)) / 1000
        self.probe = ms("probe_ms", 250)
        self.reprobe = ms("reprobe_ms", 0)
        self.end_sil = ms("end_ms", 300)
        self.hold_sil = ms("hold_ms", 1200)
        self.end_thr = float(p.get("end_threshold", 0.9))
        self.hold_thr = float(p.get("hold_threshold", 0.3))
        self.scores = []                     # (position, p) of the current utterance, for analysis
        self.reset()

    def reset(self) -> None:
        super().reset()
        import numpy as np
        self._ctx = np.zeros(CTX, dtype=np.float32)
        self._p = None
        self._scored_at = 0
        self.scores = []

    def _required(self) -> float:
        """Silence required for the current stretch, given the latest classifier score."""
        elapsed = self.pos - self.temp_end
        if elapsed < self.probe:
            return float("inf")
        if self._p is None or (self.reprobe and self.pos - self._scored_at >= self.reprobe):
            self._p = self.scorer(self._ctx)
            self._scored_at = self.pos
            self.scores.append((self.pos, self._p))
        if self._p >= self.end_thr:
            return self.end_sil
        if self._p <= self.hold_thr:
            return self.hold_sil
        return self._required_silence()

    def feed(self, chunk) -> dict:
        import numpy as np
        import torch

        self._buf = chunk if self._buf is None else np.concatenate([self._buf, chunk])
        out = {"start": None, "end_detect": None}
        i = 0
        while len(self._buf) - i >= self.window:
            win = np.ascontiguousarray(self._buf[i: i + self.window])
            i += self.window
            self.pos += self.window
            if self.done:
                continue
            self._ctx = np.concatenate([self._ctx[self.window:], win])
            with torch.no_grad():
                prob = self.model(torch.from_numpy(win), self.sr).item()
            if not self.triggered:
                if prob >= self.start_thr:
                    self.triggered = True
                    out["start"] = int(max(0, self.pos - self.pad - self.window))
                continue
            if not self.confirmed and prob >= self.end_speech_thr:
                self.confirmed = True
            speech_thr = self.end_speech_thr if self.confirmed else self.start_thr
            silence_thr = self.end_silence_thr if self.confirmed else self.start_thr - 0.15
            if prob >= speech_thr:
                self.temp_end = 0
                self._p = None
            elif prob < silence_thr:
                if not self.temp_end:
                    self.temp_end = self.pos
                elif self.pos - self.temp_end >= self._required():
                    self.done = True
                    out["end_detect"] = self.pos
                    if hasattr(self.system, "trailing_silence"):
                        self.system.trailing_silence = self.pos - self.temp_end + self.window
        self._buf = self._buf[i:]
        return out
