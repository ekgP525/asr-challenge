"""Smart Turn endpointer: Silero finds a pause, a turn-completion model decides whether it is the end.

The default endpointer and S1 decide by silence length alone, so one number trades the two failures
against each other: a short wait cuts sentences at in-sentence pauses, a long wait spends the latency
budget. This endpointer asks a second model at the pause instead:

1. Start detection is unchanged (Silero prob >= start_threshold), so the ASR gate opens as in the baselines.
2. Silence is tracked with S1's end thresholds (speech >= end_speech_threshold, silence < end_silence_threshold),
   which keep crowd noise from being counted as speech after the speaker stops.
3. After `probe_silence_ms` of silence, Smart Turn v3.2 (pipecat-ai/smart-turn-v3, BSD-2-Clause, 8 MB ONNX,
   CPU) is run on the audio from the speech start to that point (last 8 s). It returns the probability
   that the speaker has finished, judged from the audio itself (intonation, final lengthening, wording).
   prob >= complete_threshold ends the utterance there; otherwise the endpointer waits, probes again every
   `reprobe_ms` while the silence lasts (0 = one probe per pause), and ends unconditionally when the
   silence reaches `max_silence_ms`.

The model's CPU time is inside feed(), so the simulator charges it to the latency clock like any other
endpointer cost. It does not read the transcript and needs no partials.

Config example:
    "endpointer": {"type": "custom", "module": "participants.smart_turn_endpointer", "class": "SmartTurnEndpointer",
                   "params": {"probe_silence_ms": 200, "complete_threshold": 0.5, "max_silence_ms": 800}}
"""
from __future__ import annotations

MODEL_REPO = "pipecat-ai/smart-turn-v3"
MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
MAX_SECONDS = 8


class SmartTurn:
    """Completion probability for up to the last 8 s of 16 kHz audio."""

    def __init__(self, threads: int = 1):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.features = WhisperFeatureExtractor(chunk_length=MAX_SECONDS)

    def __call__(self, audio, sr: int = 16000) -> float:
        import numpy as np

        n = MAX_SECONDS * sr
        audio = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))  # the model expects left padding
        x = self.features(audio, sampling_rate=sr, return_tensors="np", padding="max_length", max_length=n,
                          truncation=True, do_normalize=True).input_features.astype(np.float32)
        return float(self.session.run(None, {self.input_name: x})[0].reshape(-1)[0])


class SmartTurnEndpointer:
    def __init__(self, cfg: dict, params: dict | None = None, system=None):
        from silero_vad import load_silero_vad

        p = params or {}
        v = cfg["vad"]
        self.sr = cfg["sample_rate"]
        self.window = v["window_size_samples"]
        self.start_thr = float(p.get("start_threshold", v["threshold"]))
        self.end_speech_thr = float(p.get("end_speech_threshold", 0.8))
        self.end_silence_thr = float(p.get("end_silence_threshold", 0.65))
        self.probe = self.sr * float(p.get("probe_silence_ms", 200)) / 1000
        self.reprobe = self.sr * float(p.get("reprobe_ms", 0)) / 1000
        self.max_silence = self.sr * float(p.get("max_silence_ms", 800)) / 1000
        self.complete_thr = float(p.get("complete_threshold", 0.5))
        self.pad = self.sr * float(p.get("speech_pad_ms", v["speech_pad_ms"])) / 1000
        self.preroll = int(self.sr * cfg.get("preroll_ms", 0) / 1000)
        self.model = load_silero_vad()
        self.turn = SmartTurn(int(p.get("threads", 1)))
        self.reset()

    def reset(self) -> None:
        self.model.reset_states()
        self._buf = None
        self._audio = []            # every window seen so far (Smart Turn input)
        self.pos = 0
        self.start = None
        self.confirmed = False      # speech seen at >= end_speech_threshold since the start event
        self.temp_end = 0
        self.next_probe = None      # stream position of the next Smart Turn call in the current pause
        self.done = False

    def _complete(self) -> bool:
        import numpy as np

        audio = np.concatenate(self._audio)[max(0, self.start - self.preroll):]
        return self.turn(audio, self.sr) >= self.complete_thr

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
            self._audio.append(win)
            with torch.no_grad():
                prob = self.model(torch.from_numpy(win), self.sr).item()
            if self.start is None:
                if prob >= self.start_thr:
                    self.start = int(max(0, self.pos - self.pad - self.window))
                    out["start"] = self.start
                continue
            # same weak-onset rule as AdaptiveSileroEndpointer
            if not self.confirmed and prob >= self.end_speech_thr:
                self.confirmed = True
            speech_thr = self.end_speech_thr if self.confirmed else self.start_thr
            silence_thr = self.end_silence_thr if self.confirmed else self.start_thr - 0.15
            if prob >= speech_thr:
                self.temp_end = 0
            elif prob < silence_thr:
                if not self.temp_end:
                    self.temp_end = self.pos
                    self.next_probe = self.temp_end + self.probe
                silence = self.pos - self.temp_end
                end = silence >= self.max_silence
                if not end and self.next_probe is not None and self.pos >= self.next_probe:
                    end = self._complete()
                    self.next_probe = self.pos + self.reprobe if self.reprobe else None
                if end:
                    self.done = True
                    out["end_detect"] = self.pos
        self._buf = self._buf[i:]
        return out
