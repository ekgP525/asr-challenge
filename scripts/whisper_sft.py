#!/usr/bin/env python3
"""Fine-tune Whisper on the CampusVoice-RT training set (participant system W4).

    python scripts/whisper_sft.py --train data/train/train_v3.jsonl --dev data/train/dev/dev.jsonl \
        --out /content/ft/whisper-turbo-w4 [--model openai/whisper-large-v3-turbo] [--resume]

Data: the jsonl files of data/scripts/build_train_set.py and build_prefix_set.py, {"audio": wav path,
"text": "language Korean<asr_text>..."}. The Qwen prompt prefix is dropped; what is left is the reference in
the evaluation set's style (spoken-form numbers, no punctuation). train_v3.jsonl also has the truncated
pairs (audio cut mid-sentence + the words heard so far, some with an empty target). They matter here too:
chunked Whisper (W2/W3) transcribes the buffer every second for the endpointer, and base Whisper writes
"감사합니다." style sentences on audio that holds little or no speech.

Training: all parameters, bf16 autocast on CUDA, AdamW, linear warm-up then linear decay. A plain loop
instead of Seq2SeqTrainer so the same file runs on Transformers 4.57 (the Qwen runtime, which the data
stages need) and 5.x. `--out/last` is rewritten every `--save-steps` optimizer steps; `--resume` continues
from it at the same position of the same shuffled epoch. After every epoch: dev loss and greedy dev CER on
the first `--dev-rows` rows. With `--hf-ckpt REPO`, `last` is also uploaded to that (private) Hub repo every
`--hf-ckpt-steps` steps and after every epoch, so a deleted VM can continue (scripts/colab_whisper_ft.sh
downloads it back). The final model and processor go to `--out/final` (Transformers format;
scripts/colab_whisper_ft.sh converts it to CTranslate2 for faster-whisper).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SR = 16000
MAX_LABELS = 448            # Whisper decoder positions


# --------------------------------------------------------------------------- #
# pure helpers (tested in tests/test_whisper_sft.py)
# --------------------------------------------------------------------------- #
def target_text(text: str) -> str:
    """Reference transcript of a training row: the part after the Qwen SFT prefix."""
    return text.split("<asr_text>")[-1].strip()


def clip_labels(ids: list, eos: int, max_len: int = MAX_LABELS) -> list:
    """Keep at most max_len label ids, ending with eos."""
    return ids if len(ids) <= max_len else ids[: max_len - 1] + [eos]


def pad_labels(rows: list, start_id: int, ignore: int = -100) -> list:
    """Right-pad label rows with `ignore`. The model prepends the decoder start token itself when it shifts
    the labels, so a start token at the head of every row is dropped."""
    if rows and all(r and r[0] == start_id for r in rows):
        rows = [r[1:] for r in rows]
    n = max(len(r) for r in rows)
    return [r + [ignore] * (n - len(r)) for r in rows]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up to 1 over `warmup` steps, then linear decay to 0 at `total`."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def epoch_batches(n_rows: int, batch_size: int, seed: int, epoch: int) -> list:
    """Shuffled index batches of one epoch; the same (seed, epoch) always gives the same order, which is
    what lets --resume skip the batches that were already used."""
    import random

    idx = list(range(n_rows))
    random.Random(seed * 1000 + epoch).shuffle(idx)
    return [idx[i: i + batch_size] for i in range(0, n_rows, batch_size)]


def read_rows(path: str, limit: int = 0) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append((r["audio"], target_text(r["text"])))
                if limit and len(rows) >= limit:
                    break
    return rows


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_audio(path: str):
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(audio[: SR * 30])


class Rows:
    """Map-style dataset: (log-mel features padded to 30 s, label ids). Features are computed in the
    loader workers."""

    def __init__(self, rows: list, processor):
        self.rows, self.fe, self.tok = rows, processor.feature_extractor, processor.tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, text = self.rows[i]
        feats = self.fe(load_audio(path), sampling_rate=SR, return_tensors="pt").input_features[0]
        return feats, clip_labels(self.tok(text).input_ids, self.tok.eos_token_id)


class Collate:
    def __init__(self, start_id: int):
        self.start_id = start_id

    def __call__(self, batch):
        import torch

        return torch.stack([f for f, _ in batch]), torch.tensor(pad_labels([l for _, l in batch], self.start_id))


def loader(ds, batches, workers: int, start_id: int):
    from torch.utils.data import DataLoader

    return DataLoader(ds, batch_sampler=batches, num_workers=workers, collate_fn=Collate(start_id),
                      persistent_workers=False, pin_memory=True)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def save_last(out: str, model, opt, state: dict) -> None:
    import torch

    tmp, last = os.path.join(out, "last.tmp"), os.path.join(out, "last")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), **state}, os.path.join(tmp, "state.pt"))
    shutil.rmtree(last, ignore_errors=True)
    os.rename(tmp, last)


def backup_last(out: str, repo: str, step: int) -> None:
    """Copy <out>/last to the Hub. A failed upload is logged and training goes on."""
    try:
        from huggingface_hub import HfApi
        t = time.time()
        HfApi().upload_folder(folder_path=os.path.join(out, "last"), repo_id=repo, path_in_repo="last",
                              commit_message=f"step {step}")
        print(json.dumps({"event": "backup", "step": step, "repo": repo, "sec": round(time.time() - t)}), flush=True)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"event": "backup_failed", "step": step, "error": repr(e)[:300]}), flush=True)


def evaluate(model, processor, rows, args, device, amp) -> dict:
    import torch
    from evaluation.metrics import cer

    ds = Rows(rows, processor)
    start = model.config.decoder_start_token_id
    batches = [list(range(i, min(i + args.bs, len(rows)))) for i in range(0, len(rows), args.bs)]
    model.eval()
    loss_sum, n, hyps = 0.0, 0, []
    with torch.no_grad():
        for feats, labels in loader(ds, batches, args.workers, start):
            feats, labels = feats.to(device), labels.to(device)
            with amp():
                loss_sum += model(input_features=feats, labels=labels).loss.item() * len(feats)
                ids = model.generate(input_features=feats, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     num_beams=1, language="korean", task="transcribe")
            n += len(feats)
            hyps += processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
    model.train()
    refs = [t for _, t in rows]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]          # CER needs a non-empty reference
    return {"dev_loss": round(loss_sum / max(1, n), 4), "dev_cer": round(cer(*zip(*pairs)), 2) if pairs else None,
            "dev_rows": n, "sample_ref": refs[0], "sample_hyp": hyps[0].strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--ga", type=int, default=2, help="gradient accumulation (effective batch = bs * ga)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--log-steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dev-rows", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training rows (smoke test)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last")
    ap.add_argument("--hf-ckpt", default="", help="Hub repo that also receives <out>/last (survives a deleted VM)")
    ap.add_argument("--hf-ckpt-steps", type=int, default=400, help="multiple of --save-steps")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute layer activations in the backward pass instead of storing them: slower, but "
                         "large-v3-turbo at batch 8 then fits a 24 GB GPU (weights + gradients + AdamW state "
                         "alone are about 13 GB)")
    args = ap.parse_args()

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    last = os.path.join(args.out, "last")
    if os.path.isdir(last) and not args.resume:
        sys.exit(f"ERROR: {last} exists. Pass --resume to continue that run, or use a new --out.")
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" else (lambda: torch.autocast("cpu", enabled=False))

    processor = WhisperProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    tok.set_prefix_tokens(language="korean", task="transcribe", predict_timestamps=False)
    prefix = tok.convert_ids_to_tokens(tok("").input_ids)
    if prefix != ["<|startoftranscript|>", "<|ko|>", "<|transcribe|>", "<|notimestamps|>", "<|endoftext|>"]:
        sys.exit(f"ERROR: unexpected label prefix {prefix}")          # labels must carry the language and task
    resumed = args.resume and os.path.isdir(last)
    model = WhisperForConditionalGeneration.from_pretrained(last if resumed else args.model).to(device)
    model.generation_config.language, model.generation_config.task = "korean", "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    start_id = model.config.decoder_start_token_id
    if args.grad_checkpoint:
        # non-reentrant: the default (reentrant) variant fails in backward on Whisper
        # ("Trying to backward through the graph a second time")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_rows = read_rows(args.train, args.limit)
    dev_rows = read_rows(args.dev, args.dev_rows) if args.dev else []
    ds = Rows(train_rows, processor)
    per_epoch = math.ceil(math.ceil(len(train_rows) / args.bs) / args.ga)
    total = per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = int(total * args.warmup_frac)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step = 0
    if resumed:
        st = torch.load(os.path.join(last, "state.pt"), map_location="cpu")
        opt.load_state_dict(st["opt"])
        step = st["step"]
    print(json.dumps({"event": "start", "model": args.model, "device": device, "train_rows": len(train_rows),
                      "dev_rows": len(dev_rows), "bs": args.bs, "ga": args.ga, "lr": args.lr, "epochs": args.epochs,
                      "steps_per_epoch": per_epoch, "total_steps": total, "resumed_at": step, "grad_checkpoint": args.grad_checkpoint}), flush=True)

    if dev_rows and not resumed:                                         # the base model on the same rows
        print(json.dumps({"event": "dev", "step": 0, **evaluate(model, processor, dev_rows, args, device, amp)},
                         ensure_ascii=False), flush=True)
    model.train()
    t0, seen, loss_acc = time.time(), 0, 0.0
    for epoch in range(step // per_epoch, args.epochs):
        if step >= total:
            break
        batches = epoch_batches(len(train_rows), args.bs, args.seed, epoch)
        batches = batches[(step - epoch * per_epoch) * args.ga:]         # resume: skip what this epoch already used
        opt.zero_grad(set_to_none=True)
        for i, (feats, labels) in enumerate(loader(ds, batches, args.workers, start_id), 1):
            feats, labels = feats.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with amp():
                loss = model(input_features=feats, labels=labels).loss
            (loss / args.ga).backward()
            loss_acc += loss.item()
            seen += 1
            if i % args.ga and i != len(batches):
                continue
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(step, total, warmup)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_steps == 0 or step == total:
                print(json.dumps({"step": step, "of": total, "epoch": round(step / per_epoch, 2),
                                  "loss": round(loss_acc / seen, 4), "lr": opt.param_groups[0]["lr"],
                                  "min_left": round((time.time() - t0) / seen * args.ga * (total - step) / 60, 1)}), flush=True)
                if device == "cuda" and step == args.log_steps:
                    print(json.dumps({"event": "memory", "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
                loss_acc, seen, t0 = 0.0, 0, time.time()
            if step % args.save_steps == 0 and step < total:
                save_last(args.out, model, opt, {"step": step})
                if args.hf_ckpt and step % args.hf_ckpt_steps == 0:
                    backup_last(args.out, args.hf_ckpt, step)
                    t0, seen, loss_acc = time.time(), 0, 0.0          # keep the upload out of min_left
            if step >= total:
                break
        if dev_rows:
            print(json.dumps({"event": "dev", "step": step, **evaluate(model, processor, dev_rows, args, device, amp)},
                             ensure_ascii=False), flush=True)
            t0 = time.time()
        save_last(args.out, model, opt, {"step": step})
        if args.hf_ckpt and step < total:
            backup_last(args.out, args.hf_ckpt, step)
            t0 = time.time()

    final = os.path.join(args.out, "final")
    shutil.rmtree(final, ignore_errors=True)
    model.save_pretrained(final)
    processor.save_pretrained(final)
    print(json.dumps({"event": "saved", "path": final, "step": step}), flush=True)
    print("SFT_DONE", flush=True)


if __name__ == "__main__":
    main()
