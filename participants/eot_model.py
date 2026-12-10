"""End-of-turn classifier: "has the speaker finished?" from the last 3 s of audio.

A Whisper-tiny encoder (pretrained, fine-tuned here) over an 80-bin log-mel of the most recent CTX_S
seconds, attention-pooled into one logit. It is asked by `participants.eot_endpointer` when the VAD has
seen a short silence, in place of waiting a fixed 500-800 ms: p(end) high -> finalize early, low -> keep
listening. The label it is trained on is the same thing the leaderboard counts as an early cut
(probe position >= reference speech_end), on Zeroth/FLEURS *train* mixed with the training noise bank
(scripts/eot_build_data.py); no evaluation audio is involved.

The checkpoint is self-contained (config, fp16 weights, mel filterbank), so inference needs only torch
and transformers' WhisperEncoder class - both present in the Qwen and the Whisper measurement runtimes.
"""
from __future__ import annotations

import numpy as np

SR = 16000
CTX_S = 3.0
CTX = int(SR * CTX_S)
N_FFT, HOP, N_MELS = 400, 160, 80
FRAMES = CTX // HOP               # 300 mel frames -> 150 encoder positions


def mel_filters():
    import librosa
    return librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS).astype(np.float32)


class LogMel:
    """Whisper's log-mel (hann 400 / hop 160, clamp to max-8 dB, (x+4)/4) for a fixed CTX-sample window."""

    def __init__(self, filters=None):
        import torch
        self.torch = torch
        self.f = torch.from_numpy(mel_filters() if filters is None else np.asarray(filters, dtype=np.float32))
        self.win = torch.hann_window(N_FFT)

    def __call__(self, audio: np.ndarray):
        """audio: float32, any length; the last CTX samples are used, left-padded with zeros. -> (80, 300)"""
        torch = self.torch
        a = np.asarray(audio[-CTX:], dtype=np.float32)
        if len(a) < CTX:
            a = np.pad(a, (CTX - len(a), 0))
        st = torch.stft(torch.from_numpy(a), N_FFT, HOP, window=self.win, return_complex=True)
        mag = st[..., :-1].abs() ** 2
        x = torch.clamp(self.f @ mag, min=1e-10).log10()
        x = torch.maximum(x, x.max() - 8.0)
        return (x + 4.0) / 4.0


def build_net(layers: int = 4, pretrained: bool = False):
    """Whisper-tiny encoder truncated to FRAMES//2 positions (and optionally to its first `layers` layers)
    + attention pooling + linear."""
    import torch
    from torch import nn
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    pos = FRAMES // 2
    cfg = WhisperConfig(d_model=384, encoder_layers=4, encoder_attention_heads=6, encoder_ffn_dim=1536,
                        num_mel_bins=N_MELS, max_source_positions=pos)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = WhisperEncoder(cfg)
            if pretrained:
                from transformers import WhisperModel
                src = WhisperModel.from_pretrained("openai/whisper-tiny").encoder.state_dict()
                src["embed_positions.weight"] = src["embed_positions.weight"][:pos]
                self.enc.load_state_dict(src)
            self.enc.layers = self.enc.layers[:layers]
            self.att = nn.Linear(384, 1)
            self.out = nn.Linear(384, 1)

        def forward(self, mel):                      # (B, 80, 300) -> (B,) logits
            h = self.enc(mel).last_hidden_state      # (B, 150, 384)
            w = torch.softmax(self.att(h).squeeze(-1), dim=-1)
            return self.out((h * w.unsqueeze(-1)).sum(1)).squeeze(-1)

    return Net()


def save(net, path: str, layers: int, meta: dict | None = None):
    import torch
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}
    torch.save({"layers": layers, "state": sd, "mel_filters": mel_filters(), "meta": meta or {}}, path)


class EotScorer:
    """p(end of turn) for the audio seen so far. CPU, single thread (its time is charged to the latency clock)."""

    def __init__(self, path: str, threads: int = 1):
        import torch
        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = build_net(ck["layers"])
        self.net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state"].items()})
        self.net.eval()
        self.mel = LogMel(ck["mel_filters"])
        self.threads = threads
        self.meta = ck.get("meta", {})

    def __call__(self, audio: np.ndarray) -> float:
        torch = self.torch
        n = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            with torch.no_grad():
                return float(torch.sigmoid(self.net(self.mel(audio).unsqueeze(0)))[0])
        finally:
            torch.set_num_threads(n)
