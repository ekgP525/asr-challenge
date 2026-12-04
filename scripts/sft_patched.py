#!/usr/bin/env python3
"""Run the official Qwen3-ASR SFT script (finetuning/qwen3_asr_sft.py) with a corrected data collator.

Why: the Qwen3-ASR processor pads *text* on the LEFT by default (Qwen3ASRProcessorKwargs._defaults:
text_kwargs.padding_side = "left"), but the official collator masks the prompt with
`labels[i, :prefix_len] = -100`, which assumes RIGHT padding. In any batch with mixed lengths every row
shorter than the longest keeps the tail of its prompt - including the <|audio_pad|> placeholders - as
prediction targets. Measured with the base 0.6B model: loss 0.37 on a single row, 12.8 on a batch of 8
Zeroth rows, 50 at the start of training; the model then spends the run learning to predict prompt tokens
and comes out worse than it went in (dev CER 6.58 vs 5.87 offline).

Fix: pad on the right, and derive the mask from the attention mask (first real token + prefix length), so
it is correct for either padding side. Audio is loaded with soundfile (librosa/numba breaks on NumPy 2.4).

Usage (same arguments as the official script):
    python scripts/sft_patched.py --sft-dir /content/Qwen3-ASR --model_path ... --train_file ... --output_dir ...
"""
import os
import sys


def mask_len(attention_mask_row, prefix_len):
    """Number of leading label positions to mask: padding before the first real token + the prompt."""
    first = next((i for i, v in enumerate(attention_mask_row) if v), len(attention_mask_row))
    return min(first + int(prefix_len), len(attention_mask_row))


def install(S):
    """Patch the official module in place (collator + audio loader). Returns the patched class."""
    import soundfile as sf

    def load_audio(path, sr=16000):
        wav, r = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if r != sr:
            import librosa
            wav = librosa.resample(wav, orig_sr=r, target_sr=sr)
        return wav

    S.load_audio = load_audio
    checked = {"done": False}

    def __call__(self, features):
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [p + t + eos for p, t in zip(prefix_texts, targets)]
        audios = [load_audio(p, sr=self.sampling_rate) for p in audio_paths]
        kw = dict(audio=audios, return_tensors="pt", padding=True, padding_side="right", truncation=False)
        full = self.processor(text=full_texts, **kw)
        prefix = self.processor(text=prefix_texts, **kw)
        prefix_lens = prefix["attention_mask"].sum(dim=1).tolist()
        am = full["attention_mask"]
        labels = full["input_ids"].clone()
        for i, pl in enumerate(prefix_lens):
            labels[i, : mask_len(am[i].tolist(), pl)] = -100
        labels[am == 0] = -100
        if not checked["done"]:                     # one-time sanity check on the first batch
            checked["done"] = True
            tok = self.processor.tokenizer
            audio_id = tok.convert_tokens_to_ids(tok.audio_token)
            assert not bool((labels == audio_id).any()), "audio placeholder tokens leaked into labels"
            row = labels[0][labels[0] != -100]
            print(f"[sft_patched] padding right, labels[0] = {tok.decode(row)!r}", flush=True)
        full["labels"] = labels
        return full

    S.DataCollatorForQwen3ASRFinetuning.__call__ = __call__
    return S.DataCollatorForQwen3ASRFinetuning


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    sft_dir = os.environ.get("SFT_DIR", "/content/Qwen3-ASR")
    if "--sft-dir" in argv:
        i = argv.index("--sft-dir")
        sft_dir = argv[i + 1]
        del argv[i:i + 2]
    sys.path.insert(0, os.path.join(sft_dir, "finetuning"))
    import qwen3_asr_sft as S  # noqa: E402
    install(S)
    sys.argv = [sys.argv[0]] + argv
    S.main()


if __name__ == "__main__":
    main()
