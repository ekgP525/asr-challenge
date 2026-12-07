"""Build the demo set with recognizable outdoor noise: data/eval/manifest_demo2.jsonl + audio/<cond>/demo2_XXXX.wav.

The demo utterances (scripts/make_demo_manifest.py PICKS) mixed again with wind or people talking only, so the
noise in the demo clips is recognizable as something heard outdoors. Everything else is data/scripts/mix_noise.py
unchanged (P.56 -26 dBov speech level, SNR 20/10/5/0 dB, 1 s lead, 2.5 s trailing pad, seeded clip/offset;
category by utterance number: even -> crowd, odd -> wind):
    python scripts/make_demo_mix.py
    SET=demo2 SYSTEMS="B4 S1b S5 W3 N1 V1 W6" bash scripts/colab_run_all.sh   # -> runs/demo2/, results/demo2/
Not an evaluation set: 10 utterances, noise picked by hand. Numbers from it do not go on a leaderboard.
"""
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data" / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
import mix_noise  # noqa: E402
from make_demo_manifest import PICKS  # noqa: E402

# Clips of the evaluation noise bank (data/noise_list.csv) picked by title: outdoor wind and people talking.
# All are CC0 and keep their level within about 8 dB from start to end (0.5 s windows), so the noise is heard
# through the whole file and a wrap-around leaves no gap. Left out: clips that fade in/out or have silent
# stretches (wind 256862, 29530, 407025), indoor/window/fan/aircraft wind, and crowd clips with tools, music,
# shouting or a single foreground speaker.
NOISE = {
    "344887": ("wind", "Sound Of Strong Wind"),
    "113173": ("wind", "wind_howling_01"),
    "199340": ("crowd", "small crowd outside hot weather"),
    "266192": ("crowd", "chattering crowd 2"),
}

EVAL = ROOT / "data" / "eval"
src = [json.loads(line) for line in (EVAL / "manifest_clean_campus.jsonl").open(encoding="utf-8")]
keep = [r for r in src if r["source_id"] in PICKS]
assert len(keep) == len(PICKS), len(keep)
with (ROOT / "data" / "noise_list.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
picked = [r for r in rows if r["freesound_id"] in NOISE]
assert len(picked) == len(NOISE) and all(r["category"] == NOISE[r["freesound_id"]][0] and r["license"] == "CC0 1.0" for r in picked)

tmp_manifest = EVAL / "manifest_clean_demo2src.jsonl"      # mix_noise reads manifest_clean_<source>.jsonl from the eval dir
with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as nl:
    w = csv.DictWriter(nl, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(picked)
try:
    with tmp_manifest.open("w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    mix_noise.main(["--sources", "demo2src", "--out", "manifest_demo2.jsonl", "--pad-after", "2.5",
                    "--id-prefix", "demo2", "--noise-list", nl.name])
finally:
    tmp_manifest.unlink(missing_ok=True)
    os.unlink(nl.name)
