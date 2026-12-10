"""Demo candidate set for the five-step walkthrough (B4 -> S1b -> S5 -> W6 -> W8b): data/eval/manifest_demo3.jsonl.

    python scripts/make_demo3.py synth     # Apple Silicon, mlx-audio: 30 sentences x 3 voices
    python scripts/make_demo3.py build     # project environment: VAD bounds, noise mixing, manifest
    SET=demo3 SYSTEMS="B4 S1b S5" bash scripts/colab_run_all.sh ; SET=demo3 SYSTEMS="W6 W8b" ...

Sentences: 30 of the 100 campus scenario questions (data/eval/campus_sentences.tsv), chosen by what each step
of the walkthrough has to show - a mid-sentence pause, an academic term, a colloquial ending that is not in
the endpointer's list of sentence-final endings.
Voices: Qwen3-TTS 1.7B Base (voice cloning) from three Zeroth *test* speakers. No system was trained on
these speakers (training used the train splits and voices cloned from train speakers), so a fine-tuned
recognizer has not heard the voice. Every take is transcribed with Whisper large-v3-turbo (MLX, not an
evaluated system) and re-synthesized until it reads back exactly, as in data/scripts/synth_tts.py.
Noise: the four steady CC0 wind / crowd clips of scripts/make_demo_mix.py, at 10 and 0 dB, 2.5 s trailing pad.
Not an evaluation set: sentences, voices and noise are picked by hand. Numbers from it go on no leaderboard.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "data", "eval")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data", "scripts"))

SENTENCES = {   # sentence id -> what it is for
    "R01": "short question", "C08": "short question", "R02": "short question",
    "L01": "pause after '싶은데,'", "A03": "pause after '잃어버렸는데,'", "E09": "pause after '바뀌었는데,'",
    "R03": "long, pause after '싶은데,'", "D03": "long, pause after '학점인데,'", "G09": "pause after '제한된다던데,'",
    "E07": "pause after '본다던데,'", "A05": "pause after '싶은데,'",
    "R06": "term 계절학기", "R08": "term 강의계획서", "X02": "term 교환학생", "L05": "terms 휴학, 계절학기",
    "M10": "term 파란학기", "G04": "term 학사경고",
    "E02": "noise: 기말고사", "S08": "noise: 고지서", "E05": "noise: 출석", "S09": "noise: 추가 등록",
    "G07": "ending 돼요", "G06": "ending 해요", "D06": "long question",
    "G01": "colloquial ending", "L02": "colloquial ending", "D05": "colloquial ending", "M04": "colloquial ending",
    "S01": "colloquial ending", "E01": "colloquial ending",
}
VOICES = {      # voice tag -> reference utterance of a Zeroth test speaker (id in data/eval/manifest.jsonl)
    "v112": "zeroth_0061_clean", "v126": "zeroth_0147_clean", "v149": "zeroth_0228_clean",
}
TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit"
CHECK_MODEL, CHECK_PROCESSOR = "mlx-community/whisper-large-v3-turbo", "openai/whisper-large-v3"
NOISE = ["344887", "113173", "199340", "266192"]       # see scripts/make_demo_mix.py
RAW = os.path.join(EVAL, "audio", "tts_demo3")
LOG = os.path.join(EVAL, "demo3_tts.jsonl")


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentences():
    with open(os.path.join(EVAL, "campus_sentences.tsv"), encoding="utf-8") as f:
        rows = {r["id"]: r["text"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
    return [(sid, rows[sid]) for sid in SENTENCES]


def synth(args):
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.stt.utils import load_model as load_stt
    from mlx_audio.tts.utils import load_model as load_tts

    from evaluation.metrics import utterance_cer

    man = {u["id"]: u for u in read_jsonl(os.path.join(EVAL, "manifest.jsonl"))}
    os.makedirs(RAW, exist_ok=True)
    refs = {}
    for tag, uid in VOICES.items():
        u = man[uid]
        a, sr = sf.read(os.path.join(EVAL, u["audio"]), dtype="float32")
        refs[tag] = (os.path.join(RAW, f"_ref_{tag}.wav"), u["text"])
        sf.write(refs[tag][0], a[int(max(0, u["speech_start"] - .15) * sr): int((u["speech_end"] + .15) * sr)], sr)
    log = {(r["sentence"], r["voice"]): r for r in read_jsonl(LOG)} if os.path.exists(LOG) else {}
    tts = load_tts(TTS_MODEL)
    stt = load_stt(CHECK_MODEL)
    if stt._processor is None:
        from transformers import WhisperProcessor
        stt._processor = WhisperProcessor.from_pretrained(CHECK_PROCESSOR)
    todo = [(sid, text, tag) for sid, text in sentences() for tag in VOICES]
    for k, (sid, text, tag) in enumerate(todo):
        wav = os.path.join(RAW, f"{sid}_{tag}.wav")
        if (sid, tag) in log and os.path.exists(wav):
            continue
        best = None
        for attempt in range(args.attempts):
            seed = random.Random(f"{args.seed}:{sid}:{tag}:{attempt}").getrandbits(32)
            mx.random.seed(seed)
            res = list(tts.generate(text=text, ref_audio=refs[tag][0], ref_text=refs[tag][1], lang_code="korean", verbose=False))
            audio = np.concatenate([np.array(r.audio, dtype=np.float32) for r in res])
            sr = res[0].sample_rate
            sf.write(wav + ".take.wav", audio, sr, subtype="PCM_16")
            heard = stt.generate(wav + ".take.wav", language="ko", verbose=False).text.strip()
            cer = utterance_cer(text, heard)
            if best is None or cer < best["check_cer"]:
                os.replace(wav + ".take.wav", wav)
                best = {"sentence": sid, "voice": tag, "text": text, "attempt": attempt, "seed": seed,
                        "duration": round(len(audio) / sr, 3), "check_cer": round(cer, 2), "check_text": heard}
            if cer == 0:
                break
        if os.path.exists(wav + ".take.wav"):
            os.remove(wav + ".take.wav")
        log[(sid, tag)] = best
        with open(LOG, "w", encoding="utf-8") as f:
            for r in log.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{k + 1}/{len(todo)} {sid} {tag} attempt {best['attempt']} {best['duration']:.1f}s cer {best['check_cer']}", flush=True)
    bad = [r for r in log.values() if r["check_cer"] > 0]
    print(f"{len(log) - len(bad)}/{len(log)} takes read back exactly")
    for r in bad:
        print(f"  {r['sentence']} {r['voice']} cer {r['check_cer']}: {r['check_text']}")


def build(args):
    import mix_noise
    from common import SR, SpeechBounds, read_wav, write_wav

    log = {(r["sentence"], r["voice"]): r for r in read_jsonl(LOG)}
    vad = SpeechBounds()
    rows = []
    k = 0
    for sid, text in sentences():
        for tag in VOICES:
            take = log.get((sid, tag))
            uid = f"demo3src_{k:04d}"
            k += 1                                   # the number fixes the noise category (even crowd, odd wind)
            if take is None or take["check_cer"] > args.max_cer:
                print(f"skip {sid} {tag}: " + ("no take" if take is None else f"check cer {take['check_cer']}"))
                continue
            audio = read_wav(os.path.join(RAW, f"{sid}_{tag}.wav"))
            b = vad(audio)
            dur = len(audio) / SR
            if b is None or b[0] > args.max_edge or dur - b[1] > args.max_edge:
                print(f"skip {sid} {tag}: {dur:.2f} s, speech at {b}")
                continue
            rel = f"audio/src/{uid}.wav"
            write_wav(os.path.join(EVAL, rel), audio)
            rows.append({"id": uid, "audio": rel, "duration": round(dur, 3), "text": text, "source": "demo3",
                         "source_id": f"{sid}_{tag}", "speaker": f"qwen3tts_clone_{VOICES[tag].rsplit('_', 1)[0]}",
                         "condition": "clean", "speech_start": round(b[0], 3), "speech_end": round(b[1], 3)})
    with open(os.path.join(ROOT, "data", "noise_list.csv"), encoding="utf-8") as f:
        noise = list(csv.DictReader(f))
    picked = [r for r in noise if r["freesound_id"] in NOISE]
    assert len(picked) == len(NOISE) and all(r["license"] == "CC0 1.0" for r in picked)
    tmp = os.path.join(EVAL, "manifest_clean_demo3src.jsonl")
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as nl:
        w = csv.DictWriter(nl, fieldnames=noise[0].keys())
        w.writeheader()
        w.writerows(picked)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        mix_noise.main(["--sources", "demo3src", "--out", "manifest_demo3.jsonl", "--pad-after", "2.5",
                        "--id-prefix", "demo3", "--noise-list", nl.name, "--snrs", "10,0"])
    finally:
        os.unlink(tmp)
        os.unlink(nl.name)
    print(f"{len(rows)} utterances x (clean, 10 dB, 0 dB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["synth", "build"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--max-cer", type=float, default=0.0, help="build: leave out takes Whisper did not read back this well")
    ap.add_argument("--max-edge", type=float, default=0.5, help="build: longest non-speech allowed before/after the speech (s)")
    a = ap.parse_args()
    {"synth": synth, "build": build}[a.stage](a)
