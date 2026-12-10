"""Choose the SenseVoice/Whisper switch point of participants.hellcat_hybrid on the organizers' dev set.

For every dev row (FLEURS dev x clean/20/10/5/0 dB, data/train/dev): the endpointer's SNR estimate over the
utterance, the fine-tuned SenseVoice transcript and the fine-tuned Whisper transcript of the whole clip, and each
one's character errors. Then the noisy-average dev CER (20/10/5/0 dB, as the leaderboard averages them) for every
switch point. The evaluation set is not read.

    python scripts/hellcat_dev_route.py participants/H14.json <Whisper CTranslate2 dir or release URL> dev_route.jsonl
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
from evaluation.metrics import CERAccumulator          # noqa: E402
from evaluation.stream_sim import build_endpointer, load_config  # noqa: E402
from participants.hellcat_hybrid import HybridStream   # noqa: E402

cfg = json.load(open(sys.argv[1]))
cfg["asr"]["params"]["whisper"] = sys.argv[2]
out = sys.argv[3]
lcfg = load_config()
sysm = HybridStream(cfg)
spec = json.loads(json.dumps(cfg["endpointer"]))
spec["module"], spec["class"] = "participants.hellcat_endpointer", "HellcatEndpointer"   # SNR estimate only
for k in ("model", "probe_ms", "reprobe_ms", "end_threshold", "hold_threshold", "end_ms_lo", "end_ms_hi", "hold_ms"):
    spec["params"].pop(k, None)
ep = build_endpointer(lcfg, spec, None)

rows = [json.loads(l) for l in open("data/train/dev/dev_manifest.jsonl", encoding="utf-8")][: int(os.environ.get("LIMIT", "0")) or None]
recs = []
for i, r in enumerate(rows):
    a, sr = sf.read(os.path.join("data/train/dev", r["audio"]), dtype="float32")
    assert sr == 16000
    ep.reset()
    for s in range(0, len(a), 8000):
        ep.feed(a[s: s + 8000])
    snr = ep.snr()
    sv = sysm.guard(sysm._pass(a)[0])
    wh = sysm.guard(sysm._whisper(a))
    cond = r["id"].rsplit("_", 1)[-1]
    acc_sv, acc_wh = CERAccumulator(), CERAccumulator()
    acc_sv.add(r["text"], sv)
    acc_wh.add(r["text"], wh)
    recs.append({"id": r["id"], "cond": cond, "snr": snr, "ref_chars": acc_sv.ref_chars,
                 "e_sv": acc_sv.edits, "e_wh": acc_wh.edits, "sv": sv, "wh": wh})
    if (i + 1) % 100 == 0:
        print(i + 1, flush=True)
with open(out, "w", encoding="utf-8") as f:
    for x in recs:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

conds = ["clean", "snr20", "snr10", "snr5", "snr0"]


def table(pick):
    res = {}
    for c in conds:
        xs = [x for x in recs if x["cond"] == c]
        e = sum(x["e_wh"] if pick(x) else x["e_sv"] for x in xs)
        res[c] = 100.0 * e / max(1, sum(x["ref_chars"] for x in xs))
    res["noisy"] = sum(res[c] for c in conds[1:]) / 4
    return res


fmt = lambda t: " ".join("%s %.2f" % (k, v) for k, v in t.items())
print("sensevoice ", fmt(table(lambda x: False)))
print("whisper    ", fmt(table(lambda x: True)))
for c in conds:
    s = [x["snr"] for x in recs if x["cond"] == c and x["snr"] is not None]
    print("snr est %-6s n=%d median %.1f p10 %.1f p90 %.1f none=%d" % (
        c, len(s), np.median(s), np.percentile(s, 10), np.percentile(s, 90),
        sum(1 for x in recs if x["cond"] == c and x["snr"] is None)))
best = None
for thr in np.arange(0, 40.5, 1.0):
    t = table(lambda x, thr=thr: x["snr"] is not None and x["snr"] < thr)
    print("switch < %4.1f dB  %s" % (thr, fmt(t)))
    if best is None or t["noisy"] < best[1]:
        best = (thr, t["noisy"])
print("BEST switch %.1f dB dev noisy %.2f" % best)
