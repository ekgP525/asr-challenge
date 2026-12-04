"""Campus scenario set: read data/eval/campus_sentences.tsv aloud with TTS.

    python data/scripts/synth_tts.py synth       # Apple Silicon, mlx-audio (TTS + Whisper check)
    python data/scripts/synth_tts.py manifest    # project environment (Silero VAD)
    python data/scripts/mix_noise.py --sources campus --out manifest_campus.jsonl

The main evaluation set is recorded read speech (news / encyclopedia sentences).
This set adds what a student would actually ask the mascot: 100 questions about
academic affairs (course registration, grades, leave of absence, graduation ...),
each annotated with the academic terms it contains. The audio is synthetic, so the
set is reported separately and never enters the ranking.

synth
  Qwen3-TTS 1.7B CustomVoice (Apache-2.0, MLX 6-bit), language "korean". Sentence k
  is read by VOICES[k % 6] (3 female, 3 male presets). The two Chinese-dialect
  presets are not used, and neither is ono_anna, which in Korean often starts with
  one or two seconds of breath noise. Sampling is seeded per sentence and attempt.
  Every take is transcribed with Whisper large-v3-turbo, a recognizer that is not
  among the evaluated systems; a take whose CER against the sentence is not 0 is
  re-synthesized (up to --attempts) and the take with the lowest CER is kept. This
  removes misreadings and stray fillers the TTS sometimes adds. Sentences that
  never reach 0 are listed at the end for listening.
  -> data/eval/audio/tts/<sentence id>.wav   24 kHz, as generated
     data/eval/campus_tts.jsonl              voice, attempt, seed, check CER per sentence

manifest
  Speech bounds come from the same Silero VAD settings as the recorded sources. A
  take with more than --max-edge seconds of non-speech before or after the speech
  (breath noise, a trailing sound) is rejected: the stage prints the `synth --redo`
  command for those sentences and writes nothing until every take passes.
  -> data/eval/audio/src/campus_XXXX.wav     16 kHz mono PCM16
     data/eval/manifest_clean_campus.jsonl   same fields as select_subset.py;
         source="campus", source_id=<sentence id>, speaker="qwen3tts_<voice>"
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ROOT, SR, SpeechBounds, read_jsonl, read_wav, write_jsonl, write_wav  # noqa: E402

TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit"
CHECK_MODEL = "mlx-community/whisper-large-v3-turbo"
CHECK_PROCESSOR = "openai/whisper-large-v3"  # the MLX conversion ships no processor files
VOICES = ["sohee", "ryan", "serena", "aiden", "vivian", "uncle_fu"]
SOURCE = "campus"


def read_sentences(path: str):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def synth(args):
    import mlx.core as mx
    import soundfile as sf
    from mlx_audio.stt.utils import load_model as load_stt
    from mlx_audio.tts.utils import load_model as load_tts

    from evaluation.metrics import utterance_cer

    sentences = read_sentences(args.sentences)
    log_path = os.path.join(args.eval_dir, "campus_tts.jsonl")
    log = {r["id"]: r for r in read_jsonl(log_path)} if os.path.exists(log_path) else {}
    redo = set(args.redo.split(",")) if args.redo else set()
    raw_dir = os.path.join(args.eval_dir, "audio", "tts")
    os.makedirs(raw_dir, exist_ok=True)

    tts = load_tts(TTS_MODEL)
    stt = load_stt(CHECK_MODEL)
    if stt._processor is None:
        from transformers import WhisperProcessor
        stt._processor = WhisperProcessor.from_pretrained(CHECK_PROCESSOR)

    for k, s in enumerate(sentences):
        sid, text = s["id"], s["text"]
        wav = os.path.join(raw_dir, f"{sid}.wav")
        voice = VOICES[k % len(VOICES)]
        old = log.get(sid)
        if old and (old["text"], old["voice"]) != (text, voice):
            old = None
        if old and os.path.exists(wav) and sid not in redo:
            continue
        first = old["attempt"] + 1 if old else 0  # --redo continues with new seeds
        best = None
        for attempt in range(first, first + args.attempts):
            seed = random.Random(f"{args.seed}:{sid}:{attempt}").getrandbits(32)
            mx.random.seed(seed)
            res = list(tts.generate_custom_voice(text=text, speaker=voice, language="korean"))
            audio = np.concatenate([np.array(r.audio, dtype=np.float32) for r in res])
            sr = res[0].sample_rate
            sf.write(wav + ".take.wav", audio, sr, subtype="PCM_16")
            heard = stt.generate(wav + ".take.wav", language="ko", verbose=False).text.strip()
            cer = utterance_cer(text, heard)
            if best is None or cer < best["check_cer"]:
                os.replace(wav + ".take.wav", wav)
                best = {"id": sid, "text": text, "voice": voice, "attempt": attempt, "seed": seed,
                        "duration": round(len(audio) / sr, 3), "check_cer": round(cer, 2), "check_text": heard}
            if cer == 0:
                break
        if os.path.exists(wav + ".take.wav"):
            os.remove(wav + ".take.wav")
        log[sid] = best
        write_jsonl(log_path, [log[x["id"]] for x in sentences if x["id"] in log])
        print(f"{k + 1}/{len(sentences)} {sid} {voice} attempt {best['attempt']} "
              f"{best['duration']:.1f}s cer {best['check_cer']}", flush=True)

    left = [log[x["id"]] for x in sentences if log[x["id"]]["check_cer"] > 0]
    print(f"{len(sentences) - len(left)}/{len(sentences)} sentences transcribed back exactly" + ("; listen to the rest:" if left else ""))
    for r in left:
        print(f"  {r['id']} {r['voice']} cer {r['check_cer']}\n    ref  {r['text']}\n    heard {r['check_text']}")


def manifest(args):
    sentences = read_sentences(args.sentences)
    log = {r["id"]: r for r in read_jsonl(os.path.join(args.eval_dir, "campus_tts.jsonl"))}
    vad = SpeechBounds()
    rows, audios, rejected = [], [], []
    for k, s in enumerate(sentences):
        take = log.get(s["id"])
        if not take or (take["text"], take["voice"]) != (s["text"], VOICES[k % len(VOICES)]):
            sys.exit(f"{s['id']}: no take for the current sentence and voice; run `synth` first")
        audio = read_wav(os.path.join(args.eval_dir, "audio", "tts", f"{s['id']}.wav"))
        dur = len(audio) / SR
        uid = f"{SOURCE}_{k:04d}"
        rel = f"audio/src/{uid}.wav"
        bounds = vad(audio)
        if bounds is None or bounds[0] > args.max_edge or dur - bounds[1] > args.max_edge:
            rejected.append(s["id"])
            print(f"reject {s['id']} {take['voice']}: {dur:.2f} s, speech at {bounds}")
            continue
        audios.append((rel, audio))
        rows.append({
            "id": uid, "audio": rel, "duration": round(dur, 3), "text": s["text"],
            "source": SOURCE, "source_id": s["id"], "speaker": f"qwen3tts_{take['voice']}",
            "condition": "clean", "speech_start": round(bounds[0], 3), "speech_end": round(bounds[1], 3),
        })
    if rejected:
        sys.exit(f"{len(rejected)} takes rejected; run: synth_tts.py synth --redo {','.join(rejected)}")
    for rel, audio in audios:
        write_wav(os.path.join(args.eval_dir, rel), audio)
    out = os.path.join(args.eval_dir, f"manifest_clean_{SOURCE}.jsonl")
    n = write_jsonl(out, rows)
    print(f"wrote {n} rows to {out} ({sum(r['duration'] for r in rows) / 60:.1f} min of audio)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["synth", "manifest"])
    ap.add_argument("--sentences", default=os.path.join(ROOT, "data", "eval", "campus_sentences.tsv"))
    ap.add_argument("--eval-dir", default=os.path.join(ROOT, "data", "eval"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--attempts", type=int, default=4, help="synth: takes per sentence until Whisper reads it back exactly")
    ap.add_argument("--redo", default=None, help="synth: comma list of sentence ids to synthesize again")
    ap.add_argument("--max-edge", type=float, default=0.5, help="manifest: longest non-speech allowed before/after the speech (s)")
    args = ap.parse_args(argv)
    {"synth": synth, "manifest": manifest}[args.stage](args)


if __name__ == "__main__":
    main()
