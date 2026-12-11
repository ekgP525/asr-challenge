"""Hellcat: SenseVoiceSmall stream + a fine-tuned Whisper large-v3-turbo final pass.

Partials (and with them the endpointer's text rule) come from SenseVoiceStream (participants/hellcat_sensevoice.py):
one non-autoregressive CTC pass over the buffer every 0.5 s, a few milliseconds each. The final transcript after the
endpoint is one greedy Whisper pass over the whole buffer (faster-whisper / CTranslate2, float16) when the
endpointer's SNR estimate for the utterance (noise power before the speech start vs. power of the windows the VAD
scores >= 0.8; participants/hellcat_endpointer.py) is below `whisper_below_snr_db`; otherwise the SenseVoice final
pass as before. Only the audio is used: nothing reads the manifest's condition.

The Whisper model is openai/whisper-large-v3-turbo fine-tuned on the participant training set
(data/train/train.jsonl: Zeroth + FLEURS *train* with non-evaluation FSD50K noise, scripts/whisper_sft.py with the
weights loaded in float32, 2 epochs, lr 1e-5, effective batch 32) and converted with ct2-transformers-converter.

    "asr": {"module": "participants.hellcat_hybrid", "class": "HybridStream",
            "params": {"decode_every_sec": 0.5, "language": "ko", "reuse_partial_ms": 64,
                       "checkpoint": "<SenseVoice fine-tuned state dict>",
                       "whisper": "<CTranslate2 model dir or Hub id>", "whisper_below_snr_db": 99}}

The endpointer must publish its estimate as `system.snr_estimate` (participants/hellcat_eot_endpointer.py does);
without an estimate the Whisper pass is used.
"""
from __future__ import annotations

import os

from participants.hellcat_sensevoice import SenseVoiceStream

CT2_FILES = ("config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "model.bin")


def _local_model(spec: str) -> str:
    """A CTranslate2 model directory for `spec`: a local directory, a Hub id (faster-whisper downloads it), or a
    URL prefix ending in "/" under which the five files lie (e.g. a GitHub release download URL)."""
    if not spec.startswith(("http://", "https://")):
        return spec
    import torch

    out = os.path.join(os.path.expanduser("~"), ".cache", "hellcat", spec.rstrip("/").rsplit("/", 1)[-1])
    os.makedirs(out, exist_ok=True)
    for name in CT2_FILES:
        if not os.path.exists(os.path.join(out, name)):
            torch.hub.download_url_to_file(spec + name, os.path.join(out, name))
    return out


class HybridStream(SenseVoiceStream):
    def __init__(self, cfg: dict):
        import numpy as np
        from faster_whisper import WhisperModel

        super().__init__(cfg)
        p = cfg.get("asr", {}).get("params", {})
        self.switch = float(p.get("whisper_below_snr_db", 99.0))
        self.wbeam = int(p.get("whisper_beam_size", 1))
        dev = "cuda" if str(self.dev).startswith("cuda") else "cpu"
        self.wmodel = WhisperModel(_local_model(p["whisper"]), device=dev,
                                   compute_type=p.get("whisper_compute_type", "float16" if dev == "cuda" else "int8"))
        self.whisper_used = 0
        self._whisper(np.zeros(16000, dtype=np.float32))          # load kernels before the first measured pass

    def _whisper(self, audio) -> str:
        segs, _ = self.wmodel.transcribe(audio, language="ko", beam_size=self.wbeam, without_timestamps=True,
                                         condition_on_previous_text=False, vad_filter=False)
        return "".join(s.text for s in segs).strip()

    def reset(self) -> None:
        super().reset()
        self.snr_estimate = None

    def finalize(self) -> str:
        if (self.snr_estimate is None or self.snr_estimate < self.switch) and len(self._audio) >= 1600:
            self.whisper_used += 1
            self.text = self.guard(self._whisper(self._audio))
            return self.text
        return super().finalize()
