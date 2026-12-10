"""Hellcat endpointer + the organizers' learned end-of-turn classifier (participants.eot_model, eot_v1.pt).

Same VAD state machine and SNR estimate as participants.hellcat_endpointer.HellcatEndpointer. Once a silence stretch
has lasted `probe_ms`, the classifier scores the last 3 s of audio that has already arrived (re-scored every
`reprobe_ms` while the stretch lasts; its compute time is charged to the latency clock like the VAD's):

    p >= end_threshold   -> end after `end_ms` of silence, moved by the estimated SNR between `end_ms_lo` (at snr_lo
                            and below) and `end_ms_hi` (at snr_hi and above)
    p <= hold_threshold  -> wait `hold_ms`
    otherwise            -> the Hellcat SNR-adaptive text rule (min_silence_ms_lo/hi, min_silence_incomplete_ms)

Only the audio is used: nothing reads the manifest's condition or timestamps.
"""
from __future__ import annotations

import os

from participants.eot_model import CTX, EotScorer
from participants.hellcat_endpointer import HellcatEndpointer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class HellcatEotEndpointer(HellcatEndpointer):
    def __init__(self, cfg: dict, params: dict | None = None, system=None):
        p = params or {}
        path = p["model"]
        if not os.path.isabs(path) and not os.path.exists(path):
            path = os.path.join(ROOT, path)
        self.scorer = EotScorer(path, threads=int(p.get("threads", 1)))
        super().__init__(cfg, params, system)
        ms = lambda k, d: float(p.get(k, d))
        self.probe_ms = ms("probe_ms", 250)
        self.reprobe_ms = ms("reprobe_ms", 0)
        self.end_ms = (ms("end_ms_lo", p.get("end_ms", 300)), ms("end_ms_hi", p.get("end_ms", 300)))
        self.hold_ms = ms("hold_ms", 2500)
        self.end_thr = float(p.get("end_threshold", 0.98))
        self.hold_thr = float(p.get("hold_threshold", 0.3))

    def reset(self) -> None:
        import numpy as np

        super().reset()
        self._ctx = np.zeros(CTX, dtype=np.float32)
        self._p = None
        self._scored_at = 0

    def _required_ms(self) -> float:
        elapsed_ms = (self.pos - self.temp_end) * 1000.0 / self.sr
        base = self._lerp(self.ms) if self._complete(self.text) else self._lerp(self.msi)
        if elapsed_ms < self.probe_ms:
            return max(base, self.probe_ms)
        if self._p is None or (self.reprobe_ms and (self.pos - self._scored_at) * 1000.0 / self.sr >= self.reprobe_ms):
            self._p = self.scorer(self._ctx)
            self._scored_at = self.pos
        if self._p >= self.end_thr:
            return self._lerp(self.end_ms)
        if self._p <= self.hold_thr:
            return self.hold_ms
        return base

    def feed(self, chunk) -> dict:
        import numpy as np
        import torch

        chunk = np.asarray(chunk, dtype=np.float32)
        self._audio.append(chunk)
        self.fed += len(chunk)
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
            power = float(np.mean(win.astype(np.float64) ** 2)) + 1e-12
            with torch.no_grad():
                prob = self.model(torch.from_numpy(win), self.sr).item()
            if not self.triggered:
                self._noise.append(power)
                if prob >= self.start_thr:
                    self.triggered = True
                    start = int(max(0, self.pos - self.pad - self.window))
                    out["start"] = start
                    self.gate = max(0, start - self.preroll)
                    ref = self._noise[:-3]
                    self.noise_pow = float(np.mean(ref)) if len(self._noise) >= 4 and ref else None
                continue
            if prob >= 0.8:
                self._speech.append(power)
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
                elif self.pos - self.temp_end >= self.sr * self._required_ms() / 1000:
                    self.done = True
                    out["end_detect"] = self.pos
                    if hasattr(self.system, "trailing_silence"):
                        self.system.trailing_silence = self.pos - self.temp_end + self.window
        self._buf = self._buf[i:]
        if self.system is not None and self.triggered:
            self.system.snr_estimate = self.snr()            # read by participants.hellcat_hybrid at finalize
        # keep the recognizer's chunk-end pass (it supplies self.text for the text rule and is cached for the ASR)
        if not self.done and self.triggered and self.system is not None and hasattr(self.system, "run"):
            audio = np.concatenate(self._audio)[self.gate: self.fed]
            text, _blank = self.system.run(audio)
            self.text = text
        return out
