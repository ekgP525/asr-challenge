"""Hellcat endpointer: Silero VAD + the recognizer's own CTC blanks + an SNR-adaptive wait.

Works with participants/hellcat_sensevoice.SenseVoiceStream. The endpoint is whichever of two rules fires first:

1. VAD rule (same as participants/adaptive_silero.py, S1/W6): after speech is confirmed at end_speech_threshold, a
   window is silence below end_silence_threshold; the required silence is `min_silence_ms` when the latest transcript
   ends with a Korean sentence-final ending and `min_silence_incomplete_ms` otherwise.
2. CTC rule, checked at the end of every 0.5 s chunk: the endpointer runs the recognizer's pass over the buffer the
   ASR is about to receive (the result is cached, so the ASR's own push()/finalize() reuse it and nothing is computed
   twice) and reads how long the recognizer has emitted only CTC blanks at the end (`trailing_blank_sec`). In babble
   and crowd noise the VAD keeps scoring the background as speech for seconds after the speaker stops, while the
   recognizer stops emitting characters; when the transcript looks complete and the blank run is >= `ctc_complete_sec`
   (or >= `ctc_incomplete_sec` when it does not), the endpoint is that chunk end.

SNR adaptation: the noise power is measured on the audio before the speech start, the speech power on windows the
VAD scores >= 0.8; the estimated SNR moves `min_silence_ms`, `min_silence_incomplete_ms` and `ctc_complete_sec`
linearly between their `_lo`
values (at `snr_lo` dB and below) and `_hi` values (at `snr_hi` dB and above). In quiet audio the VAD finds the end
quickly, so the remaining latency budget is spent waiting longer at sentence boundaries (two-sentence utterances are
otherwise cut after the first sentence); in heavy noise the wait is short. Only the audio is used: nothing reads the
manifest's condition or timestamps.

`end_detect` is always the position of the last audio the decision used (the frame for the VAD rule, the chunk end
for the CTC rule).
"""
from __future__ import annotations

from participants.adaptive_silero import FINAL_ENDINGS, looks_complete


class HellcatEndpointer:
    def __init__(self, cfg: dict, params: dict | None = None, system=None):
        from silero_vad import load_silero_vad

        p = params or {}
        v = cfg["vad"]
        self.sr = cfg["sample_rate"]
        self.window = v["window_size_samples"]
        self.preroll = int(cfg.get("preroll_ms", 0) * self.sr / 1000)
        self.start_thr = float(p.get("start_threshold", v["threshold"]))
        self.end_speech_thr = float(p.get("end_speech_threshold", 0.8))
        self.end_silence_thr = float(p.get("end_silence_threshold", 0.65))
        inc = float(p.get("min_silence_incomplete_ms", 2500))
        self.msi = (float(p.get("min_silence_incomplete_ms_lo", inc)), float(p.get("min_silence_incomplete_ms_hi", inc)))
        self.ctc_inc = p.get("ctc_incomplete_sec", 1.5)
        self.snr_lo = float(p.get("snr_lo", 5.0))
        self.snr_hi = float(p.get("snr_hi", 25.0))
        self.ms = (float(p.get("min_silence_ms_lo", p.get("min_silence_ms", 500))),
                   float(p.get("min_silence_ms_hi", p.get("min_silence_ms", 500))))
        ctc = p.get("ctc_complete_sec")
        self.ctc = None if ctc is None else (float(p.get("ctc_complete_sec_lo", ctc)), float(p.get("ctc_complete_sec_hi", ctc)))
        self.endings = FINAL_ENDINGS + tuple(p.get("extra_endings", ()))
        self.pad = self.sr * float(p.get("speech_pad_ms", v["speech_pad_ms"])) / 1000
        self.model = load_silero_vad()
        self.system = system
        self.reset()

    def reset(self) -> None:
        import numpy as np

        self.model.reset_states()
        self._buf = None
        self._audio = []                # every chunk so far (the CTC pass needs the buffer from the gate)
        self.fed = 0
        self.pos = 0
        self.triggered = False
        self.confirmed = False
        self.temp_end = 0
        self.done = False
        self.gate = None
        self.text = ""
        self._noise = []                # window powers before the start
        self._speech = []               # window powers scored >= 0.8 after the start
        self.noise_pow = None
        self._np = np

    # ------------------------------------------------------------------ helpers
    def snr(self):
        if self.noise_pow is None or not self._speech:
            return None
        return 10 * self._np.log10(self._np.mean(self._speech) / self.noise_pow)

    def _lerp(self, pair):
        s = self.snr()
        if s is None:
            return pair[0]
        a = min(1.0, max(0.0, (s - self.snr_lo) / (self.snr_hi - self.snr_lo)))
        return pair[0] + a * (pair[1] - pair[0])

    def _complete(self, text):
        return looks_complete(text, self.endings)

    # ------------------------------------------------------------------ Endpointer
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
            elif prob < silence_thr:
                if not self.temp_end:
                    self.temp_end = self.pos
                else:
                    req = self._lerp(self.ms) if self._complete(self.text) else self._lerp(self.msi)
                    if self.pos - self.temp_end >= self.sr * req / 1000:
                        self.done = True
                        out["end_detect"] = self.pos
                        if hasattr(self.system, "trailing_silence"):
                            self.system.trailing_silence = self.pos - self.temp_end + self.window
        self._buf = self._buf[i:]
        # CTC rule at the chunk end: one recognizer pass over exactly the buffer the ASR will hold after this chunk
        if not self.done and self.triggered and self.system is not None and hasattr(self.system, "run"):
            audio = np.concatenate(self._audio)[self.gate: self.fed]
            text, blank = self.system.run(audio)
            self.text = text
            if self.ctc is not None and text:
                need = self._lerp(self.ctc) if self._complete(text) else float(self.ctc_inc)
                if blank >= need:
                    self.done = True
                    out["end_detect"] = self.fed
        return out
