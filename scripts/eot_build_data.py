"""Training examples for the end-of-turn classifier (participants/eot_model.py).

    python scripts/eot_build_data.py --source zeroth --shards 0,1 --out data/eot/zeroth01.npz
    python scripts/eot_build_data.py --source fleurs --split train --out data/eot/fleurs_train.npz
    python scripts/eot_build_data.py --source fleurs --split dev   --out data/eot/fleurs_dev.npz --mixes 5 --dev

Speech: Zeroth-Korean *train* and FLEURS ko_kr *train* (dev for validation) - the evaluation set uses only
the *test* splits. Noise: data/noise_train (FSD50K clips not in the evaluation set; build_train_set.py noise).
Each utterance is level-normalized and mixed like the evaluation set (clean with the -60 dBov floor, or a
random clip at a random SNR), `--mixes` times with different noise. The mixture is then run through the
S1 endpointer's VAD state machine and an example is taken where the endpointer would have to decide:

  vad    a silence stretch has lasted 250 ms (one example per stretch) and, if it lasts, again after a
         random 300-800 ms - label 1 when the position is at or past the reference speech end, 0 when the
         speaker is only pausing (or the VAD lost a weak ending in the noise)
  forced the VAD never calls silence after the true end (babble holds its probability up): an example
         0.25-0.7 s after speech end, label 1; and a random position inside speech, label 0

The reference speech end is Silero on the clean, normalized source (data/scripts/common.SpeechBounds),
the same definition the evaluation manifests use. Stored per example: 8-bit log-mel (80 x 300) of the
3 s before the position, label, and metadata. Nothing is written as audio.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import sys
import tarfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data", "scripts"))

from build_train_set import _BAD, mix_one, normalize_speech  # noqa: E402
from common import SR, SpeechBounds, read_wav, to_mono_float32  # noqa: E402
from participants.eot_model import LogMel  # noqa: E402

W = 512


def vad_probs(model, audio):
    import torch
    model.reset_states()
    with torch.no_grad():
        return [model(torch.from_numpy(audio[k * W:(k + 1) * W]), SR).item() for k in range(len(audio) // W)]


def stretches(p, start_thr=0.5, sp=0.8, sil=0.65):
    """Silence stretches of AdaptiveSileroEndpointer if it never ended: [(temp_end, last_pos)] in samples."""
    trig = conf = False
    temp = 0
    out = []
    for k, pr in enumerate(p):
        pos = (k + 1) * W
        if not trig:
            trig = pr >= start_thr
            continue
        if not conf and pr >= sp:
            conf = True
        s_thr = sp if conf else start_thr
        l_thr = sil if conf else start_thr - 0.15
        if pr >= s_thr:
            if temp:
                out.append((temp, pos - W))
            temp = 0
        elif pr < l_thr and not temp:
            temp = pos
    if temp:
        out.append((temp, len(p) * W))
    return trig, out


def iter_zeroth(shards, split="train"):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for s in shards:
        name = f"data/{split}-{s:05d}-of-00006.parquet"
        print(f"downloading kresnik/zeroth_korean/{name}", flush=True)
        path = hf_hub_download("kresnik/zeroth_korean", name, repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["id", "speaker_id", "text", "audio"]):
            d = batch.to_pydict()
            for i in range(len(d["id"])):
                if not _BAD.search(d["text"][i]):
                    yield f"zeroth_train_{d['id'][i]}", d["audio"][i]["bytes"], "zeroth"


def iter_fleurs(split):
    """One sequential pass over the split's tar.gz (1.4 GB for train)."""
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/ko_kr/{split}.tsv", repo_type="dataset")
    ok = set()
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if not _BAD.search(r[2].strip().strip('"')):
                ok.add(r[1])
    tgz = hf_hub_download("google/fleurs", f"data/ko_kr/audio/{split}.tar.gz", repo_type="dataset")
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            name = os.path.basename(m.name)
            if m.isfile() and name in ok:
                yield f"fleurs_{split}_{name[:-4]}", tf.extractfile(m).read(), "fleurs"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["zeroth", "fleurs"], required=True)
    ap.add_argument("--shards", default="0")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mixes", type=int, default=3)
    ap.add_argument("--dev", action="store_true", help="fixed conditions clean/20/10/5/0 dB instead of random")
    ap.add_argument("--noise-dir", default=os.path.join(ROOT, "data", "noise_train"))
    ap.add_argument("--noise-list", default=os.path.join(ROOT, "data", "noise_train_list.csv"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)

    import soundfile as sf
    from silero_vad import load_silero_vad

    bank = {}
    with open(a.noise_list, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bank.setdefault(r["category"], []).append(r)
    cats = sorted(bank)
    ncache = {}

    def noise(rel):
        if rel not in ncache:
            ncache[rel] = read_wav(os.path.join(a.noise_dir, rel))
        return ncache[rel]

    vad = load_silero_vad()
    bounds = SpeechBounds()
    mel = LogMel()
    X, XM, Y, M = [], [], [], []
    src = iter_zeroth([int(s) for s in a.shards.split(",")]) if a.source == "zeroth" else iter_fleurs(a.split)
    n_utt = 0
    for uid, wav, source in src:
        try:
            audio, sr = sf.read(io.BytesIO(wav), dtype="float32")
        except Exception:
            continue
        audio = to_mono_float32(audio, sr)
        if not (1.5 <= len(audio) / SR <= 20.0):
            continue
        norm = normalize_speech(audio)
        if norm is None:
            continue
        b = bounds(norm[0])
        if b is None:
            continue
        n_utt += 1
        for k in range(a.mixes):
            rng = random.Random(f"{a.seed}:{uid}:{k}")
            if a.dev:
                snr = [None, 20.0, 10.0, 5.0, 0.0][k % 5]
            else:
                snr = None if rng.random() < 0.15 else rng.uniform(-3.0, 22.0)
            lead, trail = rng.uniform(0.3, 1.5), rng.uniform(2.0, 3.0)
            cat, clip = None, None
            if snr is not None:
                cat = rng.choice(cats)
                clip = rng.choice(bank[cat])
            mix, info = mix_one(audio, noise(clip["file"]) if clip else None, snr, lead, trail, rng, rng.getrandbits(32))
            if mix is None:
                continue
            s_end = int((lead + b[1]) * SR)
            s_start = int((lead + b[0]) * SR)
            trig, st = stretches(vad_probs(vad, mix))
            picks = []                                   # (pos, kind, ms into the stretch)
            for temp, last in st:
                p1 = temp + int(0.25 * SR) // W * W
                if p1 <= last:
                    picks.append((p1, "vad", 250))
                    d = rng.uniform(0.3, 0.8)
                    p2 = temp + int(d * SR) // W * W
                    if p2 <= last:
                        picks.append((p2, "vad", int(d * 1000)))
            if not any(t <= s_end + int(0.7 * SR) and l >= s_end + int(0.25 * SR) for t, l in st):
                picks.append((min(len(mix), s_end + int(rng.uniform(0.25, 0.7) * SR)), "forced", -1))
            if rng.random() < 0.5 and s_end - s_start > SR:
                p = rng.randrange(s_start + SR // 2, s_end - SR // 4)
                if not any(t <= p <= l for t, l in st):
                    picks.append((p, "forced", -1))
            for pos, kind, ms in picks:
                f = mel(mix[:pos]).numpy()
                XM.append(float(f.max()))                # log-mel spans [max-2, max]: 8 bits are enough
                X.append(np.round((f - f.max() + 2.0) * 127.5).astype(np.uint8))
                Y.append(int(pos >= s_end))
                M.append((uid, source, "clean" if snr is None else f"{snr:.1f}", cat or "", kind, ms,
                          round((pos - s_end) / SR, 3)))
        if n_utt % 200 == 0:
            print(f"{n_utt} utterances, {len(Y)} examples, positives {sum(Y)}", flush=True)
        if a.limit and n_utt >= a.limit:
            break
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, x=np.stack(X), xmax=np.array(XM, dtype=np.float32), y=np.array(Y, dtype=np.int8), meta=np.array(M, dtype=object))
    print(f"wrote {a.out}: {len(Y)} examples from {n_utt} utterances, positives {sum(Y)}")


if __name__ == "__main__":
    main()
