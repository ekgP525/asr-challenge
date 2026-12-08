"""Hellcat / CampusVoice-RT: fine-tune SenseVoiceSmall on noisy Korean read speech.

Training data: the organizer's participant training set (data/scripts/build_train_set.py) - Zeroth Korean *train*
and FLEURS ko_kr *train* mixed with FSD50K noise clips that are NOT in the evaluation set, SNR U(-3, 20) dB, 15%
clean.  Checkpoint selection: CER on FLEURS ko_kr *dev* x {clean, 20, 10, 5, 0 dB} (organizer's dev set).
The evaluation set is never read here.

Targets: <|ko|><|NEUTRAL|><|Speech|><|woitn|> + the transcript normalized with the challenge normalizer (no
punctuation), i.e. exactly what the recognizer is asked to output at inference (language ko, woitn).

  python scripts/hellcat_ft_sensevoice.py --out runs/hellcat_ft --epochs 2 --batch_sec 160 --lr 5e-5 --eval_every 400
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import soundfile as sf
import torch

REPO = os.environ.get("CV_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from evaluation.metrics import cer
from evaluation.normalizer import normalize

TRAIN = os.path.join(REPO, "data", "train")


def read_manifest(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load_wav(rel, base):
    x, sr = sf.read(os.path.join(base, rel), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == 16000
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_sec", type=float, default=240.0)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a", encoding="utf-8")

    def say(*s):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    from funasr import AutoModel
    from funasr.utils.load_utils import extract_fbank
    am = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)
    model, tok, fe = am.model, am.kwargs["tokenizer"], am.kwargs["frontend"]
    sys.path.insert(0, os.path.join(REPO, "participants"))
    from participants.hellcat_sensevoice import SenseVoiceStream
    PRE = [tok.encode(t, allowed_special="all")[0] for t in ("<|ko|>", "<|NEUTRAL|>", "<|Speech|>", "<|woitn|>")]

    train = read_manifest(os.path.join(TRAIN, "train_manifest.jsonl"))
    dev = read_manifest(os.path.join(TRAIN, "dev", "dev_manifest.jsonl"))
    for r in train:
        r["ids"] = PRE + tok.encode(normalize(r["text"]), allowed_special="all")
    train = [r for r in train if 4 < len(r["ids"]) <= 204]
    say("train utterances", len(train), "hours %.1f" % (sum(r["duration"] for r in train) / 3600), "| dev", len(dev))

    # a recognizer object that shares the weights being trained, for dev CER
    rec = SenseVoiceStream.__new__(SenseVoiceStream)
    rec.model, rec.tok, rec.frontend, rec.dev = model, tok, fe, "cuda:0"
    with torch.no_grad():
        rec._lq = model.embed(torch.LongTensor([[model.lid_dict["ko"]]]).cuda())
        rec._eq = model.embed(torch.LongTensor([[1, 2]]).cuda())
        rec._tq = model.embed(torch.LongTensor([[model.textnorm_dict["woitn"]]]).cuda())
    dev_audio = {r["id"]: load_wav(r["audio"], os.path.join(TRAIN, "dev")) for r in dev}

    def dev_eval(tag):
        model.eval()
        with torch.no_grad():
            lq = model.embed(torch.LongTensor([[model.lid_dict["ko"]]]).cuda())
            rec._lq, rec._eq = lq, model.embed(torch.LongTensor([[1, 2]]).cuda())
            rec._tq = model.embed(torch.LongTensor([[model.textnorm_dict["woitn"]]]).cuda())
            hyp = {r["id"]: rec._pass(dev_audio[r["id"]])[0] for r in dev}
        res = {}
        for c in sorted({r["condition"] for r in dev}):
            rs = [r for r in dev if r["condition"] == c]
            res[c] = cer([r["text"] for r in rs], [hyp[r["id"]] for r in rs])
        noisy = np.mean([v for k, v in res.items() if k != "clean"])
        say("DEV %s | noisy %.2f | %s" % (tag, noisy, " ".join("%s %.2f" % kv for kv in sorted(res.items()))))
        model.train()
        return noisy

    best = dev_eval("base")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    # length-bucketed batches of ~batch_sec seconds of audio
    def batches():
        idx = sorted(range(len(train)), key=lambda i: train[i]["duration"] + random.random())
        out, cur, sec = [], [], 0.0
        for i in idx:
            d = train[i]["duration"]
            if cur and (sec + d > a.batch_sec or len(cur) >= 64):
                out.append(cur); cur, sec = [], 0.0
            cur.append(i); sec += d
        if cur:
            out.append(cur)
        random.shuffle(out)
        return out
    nb = len(batches())
    total = a.epochs * nb
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    say("steps", total, "(%d per epoch)" % nb)
    model.train()
    step, t0, run = 0, time.time(), []
    for ep in range(a.epochs):
        for b in batches():
            rows = [train[i] for i in b]
            wavs = [torch.from_numpy(load_wav(r["audio"], TRAIN)) for r in rows]
            speech, slen = extract_fbank(wavs, data_type="sound", frontend=fe)
            L = max(len(r["ids"]) for r in rows)
            text = torch.full((len(rows), L), -1, dtype=torch.long)
            for k, r in enumerate(rows):
                text[k, : len(r["ids"])] = torch.tensor(r["ids"])
            tlen = torch.tensor([len(r["ids"]) for r in rows])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, stats, _ = model(speech.cuda(), slen.cuda(), text.cuda(), tlen.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            step += 1
            run.append(float(stats["loss_ctc"]))
            if step % 50 == 0:
                say("epoch %d step %d/%d | ctc %.3f | lr %.2e | %.1f min left | gpu %.1f GB" % (
                    ep + 1, step, total, np.mean(run[-50:]), sched.get_last_lr()[0], (total - step) * (time.time() - t0) / step / 60,
                    torch.cuda.max_memory_allocated() / 2 ** 30))
            if step % a.eval_every == 0 or step == total:
                noisy = dev_eval("step%d" % step)
                if noisy < best:
                    best = noisy
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(a.out, "best.pt"))
                    say("saved best.pt (dev noisy %.2f)" % best)
    say("EXIT best dev noisy %.2f" % best)


if __name__ == "__main__":
    main()
