#!/usr/bin/env python3
"""Truncated-audio training pairs for streaming fine-tuning (S3 v3).

Why: the streaming simulator re-transcribes the audio accumulated so far every 0.5 s chunk and commits all
but the last 5 tokens. A model fine-tuned on complete sentences only has never seen audio that stops
mid-sentence, so on 0.5-2 s of speech it writes a fluent complete sentence (dev streaming CER 92% for S3 v2
although its offline CER is 5.35%, better than the base model). The fix is to show it truncated audio paired
with exactly the words that were audible.

Stage `align`  (GPU): Qwen3-ForcedAligner-0.6B word timestamps for every training utterance, computed on the
    clean source audio (the same bytes build_train_set.py mixed) and shifted by the lead pad `speech_start`
    -> data/train/train_align.jsonl  {id, words: [[text, start, end], ...]}   (resumable)
Stage `cut`   (CPU): for each utterance, `--per-utt` cuts: audio = mixed file from (speech_start - U(0,0.4))
    to a whole number of 0.5 s chunks that ends before the speech ends, text = source text up to the last
    word whose aligned end <= cut - margin (possibly empty).
    -> data/train/audio_prefix/<id>_p<k>.wav, train_prefix.jsonl, train_prefix_manifest.jsonl
    -> data/train/train_v3.jsonl = train.jsonl + train_prefix.jsonl, shuffled (TRAIN= for colab_finetune.sh)
TTS rows (synth_tts_train.py mix, manifest train_tts_manifest.jsonl with `src_audio`) use the same stages:
    build_prefix_set.py align --manifest train_tts_manifest.jsonl
    build_prefix_set.py cut   --manifest train_tts_manifest.jsonl --name train_tts_prefix --merge ''
    build_prefix_set.py merge --merge train_v4 --merge-parts train.jsonl train_prefix.jsonl train_tts.jsonl train_tts_prefix.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ROOT, SR, read_jsonl, read_wav, to_mono_float32, write_jsonl, write_wav  # noqa: E402
from build_train_set import SFT_PREFIX, iter_fleurs, iter_zeroth_train  # noqa: E402

CHUNK_S = 0.5          # simulator chunk (evaluation/stream_sim.py, participants/S3.json)


# --------------------------------------------------------------------------- #
# pure helpers (tested in tests/test_build_prefix_set.py)
# --------------------------------------------------------------------------- #
def token_end_offsets(text: str, tokens: list[str]) -> list[int] | None:
    """Map aligner tokens (letters/digits only, in order) back to end offsets in `text`.

    The aligner drops punctuation and may split an eojeol into two tokens, so match character by character,
    skipping anything in `text` that is not the next token character. None if the tokens do not fit `text`.
    """
    ends, p = [], 0
    for tok in tokens:
        for ch in tok:
            while p < len(text) and text[p] != ch:
                p += 1
            if p >= len(text):
                return None
            p += 1
        ends.append(p)
    return ends


def prefix_text(text: str, ends: list[int], word_ends: list[float], cut_t: float, margin: float) -> str:
    """Source text up to the last word fully audible before `cut_t - margin`; '' if none."""
    last = -1
    for i, e in enumerate(word_ends):
        if e <= cut_t - margin:
            last = i
    if last < 0:
        return ""
    if last == len(ends) - 1:
        return text.strip()                      # every word audible: keep the full text incl. punctuation
    return text[: ends[last]].rstrip()


def choose_cuts(speech_start: float, speech_end: float, rng: random.Random, n: int, duration: float,
                head_jitter: float = 0.4, tail_margin: float = 0.15) -> list[tuple[float, float]]:
    """(start, cut) pairs: start near the speech onset (the simulator feeds audio from the VAD start), cut =
    start + k*CHUNK_S strictly inside the speech. Empty if the utterance is too short to truncate."""
    out = []
    for _ in range(n):
        start = max(0.0, speech_start - rng.uniform(0.0, head_jitter))
        kmax = int((speech_end - tail_margin - start) // CHUNK_S)
        if kmax < 1:
            continue
        k = rng.randint(1, kmax)
        cut = start + k * CHUNK_S
        if cut <= duration:
            out.append((round(start, 3), round(cut, 3)))
    return out


def plausible(words: list, speech_start: float, speech_end: float, tol: float = 0.5) -> bool:
    """Reject alignments that run outside the speech or are not monotonic."""
    if not words:
        return False
    prev = 0.0
    for _, s, e in words:
        if s < speech_start - tol or e > speech_end + tol or e < s or s < prev - 0.05:
            return False
        prev = s
    return True


# --------------------------------------------------------------------------- #
# stage align
# --------------------------------------------------------------------------- #
def stage_align(args):
    import io
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ForcedAligner

    manifest = {r["id"]: r for r in read_jsonl(os.path.join(args.out_dir, args.manifest))}
    done = set()
    if os.path.exists(args.align_file):
        done = {r["id"] for r in read_jsonl(args.align_file)}
        print(f"resuming: {len(done)} already aligned")
    todo = {k for k in manifest if k not in done}
    if not todo:
        print("nothing to do"); return

    shards = []
    if args.zeroth_shards != "none":
        if "-" in args.zeroth_shards:
            a, b = args.zeroth_shards.split("-"); shards = list(range(int(a), int(b) + 1))
        else:
            shards = [int(x) for x in args.zeroth_shards.split(",")]

    def sources():
        for t in iter_zeroth_train(shards):
            yield t
        if not args.no_fleurs:
            yield from iter_fleurs("train")

    aligner = Qwen3ForcedAligner.from_pretrained(args.aligner, dtype=torch.bfloat16, device_map="cuda:0")
    batch, n_ok, n_bad = [], 0, 0
    f = open(args.align_file, "a", encoding="utf-8")

    def flush():
        nonlocal n_ok, n_bad
        if not batch:
            return
        res = aligner.align([(a, SR) for _, a, _ in batch], [t for _, _, t in batch], language="Korean")
        for (uid, _, _), r in zip(batch, res):
            m = manifest[uid]
            words = [[it.text, round(it.start_time + m["speech_start"], 3), round(it.end_time + m["speech_start"], 3)]
                     for it in r]
            ok = plausible(words, m["speech_start"], m["speech_end"]) and \
                token_end_offsets(m["text"], [w[0] for w in words]) is not None
            n_ok += ok; n_bad += (not ok)
            f.write(json.dumps({"id": uid, "ok": ok, "words": words}, ensure_ascii=False) + "\n")
        f.flush(); batch.clear()

    def feed(uid, audio, sr, text):
        batch.append((uid, to_mono_float32(audio, sr), text))
        if len(batch) >= args.batch_size:
            flush()
            if (n_ok + n_bad) % (args.batch_size * 50) == 0:
                print(f"  aligned {n_ok + n_bad}/{len(todo)} (rejected {n_bad})", flush=True)

    # rows that record their clean source file (TTS rows from synth_tts_train.py) are read from disk
    with_src = [k for k in todo if manifest[k].get("src_audio")]
    for uid in with_src:
        audio, sr = sf.read(os.path.join(args.out_dir, manifest[uid]["src_audio"]), dtype="float32")
        feed(uid, audio, sr, manifest[uid]["text"])
    if len(with_src) < len(todo):
        for t in sources():
            if t["uid"] in todo and not manifest[t["uid"]].get("src_audio"):
                audio, sr = sf.read(io.BytesIO(t["wav_bytes"]), dtype="float32")
                feed(t["uid"], audio, sr, t["text"])
    flush(); f.close()
    print(f"align: {n_ok} ok, {n_bad} rejected -> {args.align_file}")


# --------------------------------------------------------------------------- #
# stage cut
# --------------------------------------------------------------------------- #
def stage_cut(args):
    out_dir = args.out_dir
    manifest = list(read_jsonl(os.path.join(out_dir, args.manifest)))
    align = {r["id"]: r for r in read_jsonl(args.align_file) if r.get("ok")}
    os.makedirs(os.path.join(out_dir, "audio_prefix"), exist_ok=True)
    rows, n_empty, n_full, skipped = [], 0, 0, 0
    for m in manifest:
        a = align.get(m["id"])
        if a is None:
            skipped += 1; continue
        words = a["words"]
        ends = token_end_offsets(m["text"], [w[0] for w in words])
        rng = random.Random(f"{args.seed}:prefix:{m['id']}")
        audio = None
        for k, (start, cut) in enumerate(choose_cuts(m["speech_start"], m["speech_end"], rng, args.per_utt, m["duration"])):
            text = prefix_text(m["text"], ends, [w[2] for w in words], cut, args.margin)
            if text == "":
                n_empty += 1
            elif text == m["text"].strip():
                n_full += 1
            if audio is None:
                audio = read_wav(os.path.join(out_dir, m["audio"]))
            seg = audio[int(round(start * SR)): int(round(cut * SR))]
            rel = f"audio_prefix/{m['id']}_p{k}.wav"
            write_wav(os.path.join(out_dir, rel), seg)
            rows.append({"id": f"{m['id']}_p{k}", "audio": rel, "text": text, "parent": m["id"], "start": start,
                         "cut": cut, "duration": round(cut - start, 3), "condition": m["condition"],
                         "snr_db": m.get("snr_db"), "source": m["source"], "n_words": sum(w[2] <= cut - args.margin for w in words),
                         "n_words_total": len(words)})
        if len(rows) % 2000 < args.per_utt:
            print(f"  {len(rows)} prefix rows", flush=True)
    rows.sort(key=lambda r: r["id"])
    sft = [{"audio": os.path.abspath(os.path.join(out_dir, r["audio"])), "text": SFT_PREFIX + r["text"]} for r in rows]
    write_jsonl(os.path.join(out_dir, f"{args.name}.jsonl"), sft)
    write_jsonl(os.path.join(out_dir, f"{args.name}_manifest.jsonl"), rows)
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"prefix: {len(rows)} rows, {hours:.1f} h, empty text {n_empty}, full text {n_full}, "
          f"utterances without alignment {skipped}")

    if args.merge:
        merge(out_dir, args.merge, args.merge_parts + [f"{args.name}.jsonl"], args.seed)


def merge(out_dir, name, parts, seed):
    rows, counts = [], []
    for p in parts:
        r = list(read_jsonl(os.path.join(out_dir, p)))
        rows += r; counts.append(f"{p}:{len(r)}")
    random.Random(seed).shuffle(rows)
    write_jsonl(os.path.join(out_dir, f"{name}.jsonl"), rows)
    print(f"{name}.jsonl: {len(rows)} rows = " + " + ".join(counts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["align", "cut", "merge"])
    ap.add_argument("--manifest", default="train_manifest.jsonl", help="manifest inside --out-dir (train_tts_manifest.jsonl for TTS rows)")
    ap.add_argument("--name", default="train_prefix", help="cut: output name (<name>.jsonl, <name>_manifest.jsonl)")
    ap.add_argument("--merge", default="train_v3", help="cut/merge: write <merge>.jsonl from --merge-parts (+ the cut output); '' = skip")
    ap.add_argument("--merge-parts", nargs="*", default=["train.jsonl"], help="jsonl files inside --out-dir to merge first")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--align-file", default=None, help="default <out-dir>/train_align.jsonl")
    ap.add_argument("--aligner", default="Qwen/Qwen3-ForcedAligner-0.6B")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--zeroth-shards", default="0-5", help="same value as the speech stage")
    ap.add_argument("--no-fleurs", action="store_true")
    ap.add_argument("--per-utt", type=int, default=1, help="truncated rows per utterance")
    ap.add_argument("--margin", type=float, default=0.1, help="a word counts as audible if it ends this long before the cut")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    args.align_file = args.align_file or os.path.join(args.out_dir, args.manifest.replace("_manifest.jsonl", "_align.jsonl"))
    if args.stage == "merge":
        merge(args.out_dir, args.merge, args.merge_parts, args.seed)
    else:
        (stage_align if args.stage == "align" else stage_cut)(args)


if __name__ == "__main__":
    main()
