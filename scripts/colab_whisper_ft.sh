#!/bin/bash
# W4 end-to-end on a Colab VM (run from the repo root after `huggingface-cli login` with a write token):
#   install -> train set (same stages as colab_pipeline.sh) -> fine-tune Whisper -> CTranslate2 -> HF upload -> dev CER
# Every stage is skipped if its output already exists, so re-running after a disconnect continues where it stopped
# (the fine-tune resumes from $OUT/last). A VM that already ran colab_pipeline.sh has the train set; the stages are
# then skipped. $OUT/last is also uploaded to the private repo $CKPT_REPO every $CKPT_STEPS steps: on a new VM (the
# old one deleted) it is downloaded back and the fine-tune continues from there. The repo is deleted after the final
# model is uploaded. Keep EPOCHS the same when continuing (the learning-rate schedule depends on it).
#   nohup bash scripts/colab_whisper_ft.sh > w4.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
MODEL="${MODEL:-openai/whisper-large-v3-turbo}"
HF_REPO="${HF_REPO:-ekgP115/campusvoice-rt-w4-turbo}"      # private; CTranslate2 files at the root = participants/W4.json "model"
TRAIN="${TRAIN:-data/train/train_v3.jsonl}"
DEV="${DEV:-data/train/dev/dev.jsonl}"
OUT="${OUT:-/content/ft/whisper-turbo-w4}"
CKPT_REPO="${CKPT_REPO:-$HF_REPO-ckpt}"; CKPT_STEPS="${CKPT_STEPS:-400}"
EPOCHS="${EPOCHS:-1}"; LR="${LR:-1e-5}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "== $(date) GPU: $GPU"
# 24 GB cards (L4): batch 8 only fits with gradient checkpointing (without it: CUDA out of memory at 22 GB)
case "$GPU" in *A100*|*H100*) BS="${BS:-16}"; GA="${GA:-2}"; GC="${GC:-}";; *) BS="${BS:-8}"; GA="${GA:-4}"; GC="${GC---grad-checkpoint}";; esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# qwen-asr: the forced aligner of the truncated-pair stage; faster-whisper: conversion check and dev CER
python -c "import qwen_asr, silero_vad, datasets, faster_whisper" 2>/dev/null || \
  pip -q install -U "qwen-asr[vllm]" datasets soundfile librosa silero-vad==6.2.3 huggingface_hub faster-whisper >pip.log 2>&1 || { tail -20 pip.log; exit 1; }
echo "== $(date) packages ready"; python -c "from importlib.metadata import version as v; print({n: v(n) for n in ('torch', 'transformers', 'faster-whisper', 'ctranslate2')})"

# before the long stages: fails here if the token is missing or read-only
python - "$CKPT_REPO" <<'PY'
import sys
from huggingface_hub import HfApi
HfApi().create_repo(sys.argv[1], private=True, exist_ok=True); print("checkpoint repo", sys.argv[1])
PY

[ -f data/noise_train_list.csv ] || python data/scripts/build_train_set.py noise --per-category 150
[ -f data/train/train.jsonl ] || python data/scripts/build_train_set.py speech --workers $(( $(nproc) - 1 ))
[ -f data/train/train_v3.jsonl ] || { python data/scripts/build_prefix_set.py align --batch-size 16; python data/scripts/build_prefix_set.py cut --per-utt 1; }
echo "== $(date) train set ready: $(wc -l < "$TRAIN") rows, dev $(wc -l < "$DEV")"

if [ ! -f "$OUT/final/model.safetensors" ]; then
  if [ ! -d "$OUT/last" ]; then
    python - "$CKPT_REPO" "$OUT" <<'PY'
import os, sys
from huggingface_hub import HfApi, snapshot_download
repo, out = sys.argv[1], sys.argv[2]
files = HfApi().list_repo_files(repo)
if "last/state.pt" in files and "last/model.safetensors" in files:
    snapshot_download(repo, allow_patterns=["last/*"], local_dir=out)
    print("checkpoint downloaded from", repo, sorted(os.listdir(os.path.join(out, "last"))))
else:
    print("no checkpoint in", repo)
PY
  fi
  RESUME=""; [ -d "$OUT/last" ] && RESUME="--resume"
  echo "== $(date) fine-tune model=$MODEL out=$OUT bs=$BS ga=$GA lr=$LR epochs=$EPOCHS $GC $RESUME"
  python scripts/whisper_sft.py --model "$MODEL" --train "$TRAIN" --dev "$DEV" --out "$OUT" \
      --bs "$BS" --ga "$GA" --lr "$LR" --epochs "$EPOCHS" \
      --hf-ckpt "$CKPT_REPO" --hf-ckpt-steps "$CKPT_STEPS" $GC $RESUME 2>&1 | tee -a sft.log | grep --line-buffered -E "^\{|SFT_DONE|ERROR" || true
fi
[ -f "$OUT/final/model.safetensors" ] || { echo "fine-tune did not finish"; tail -30 sft.log; exit 1; }
echo "== $(date) fine-tune done"

if [ ! -f "$OUT/ct2/model.bin" ]; then
  ct2-transformers-converter --model "$OUT/final" --output_dir "$OUT/ct2" --copy_files tokenizer.json preprocessor_config.json --quantization float16 --force
fi
# the converted model through the same wrapper the simulator uses (CPU: no CUDA libraries needed for this check)
python - "$OUT/ct2" "$DEV" <<'PY'
import json, sys
import soundfile as sf
from participants.asr_models import FasterWhisper
sys.path.insert(0, "scripts")
from whisper_sft import target_text
row = json.loads(open(sys.argv[2], encoding="utf-8").readline())
audio, _ = sf.read(row["audio"], dtype="float32")
m = FasterWhisper({"model": sys.argv[1], "asr": {"params": {"device": "cpu"}}})
print("ref:", target_text(row["text"])); print("hyp:", m.transcribe(audio, 16000))
PY
echo "== $(date) CTranslate2 model ready: $OUT/ct2"

python - "$OUT" "$HF_REPO" "$CKPT_REPO" <<'PY'
import sys
from huggingface_hub import HfApi
out, repo = sys.argv[1], sys.argv[2]
api = HfApi(); api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path=f"{out}/ct2", repo_id=repo)                       # root: what faster-whisper downloads
api.upload_folder(folder_path=f"{out}/final", repo_id=repo, path_in_repo="hf")  # Transformers format, for the record
print("uploaded", repo)
api.delete_repo(sys.argv[3], missing_ok=True); print("deleted", sys.argv[3])    # training checkpoints, no longer needed
PY
echo "== $(date) W4_UPLOADED"

# dev CER (FLEURS dev x 5 conditions, never the evaluation set): base vs fine-tuned weights with the same settings,
# chunked (W3 -> W4) and offline (W1 -> W5)
# faster-whisper (CTranslate2) loads the CUDA 12 cuBLAS and cuDNN 9 itself; point it at the pip copies
pip -q install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10" >>pip.log 2>&1 || true
export LD_LIBRARY_PATH="$(python -c "import glob, site; print(':'.join(d for sp in site.getsitepackages() for d in glob.glob(sp + '/nvidia/*/lib')))"):${LD_LIBRARY_PATH:-}"
MAN=data/train/dev/dev_manifest.jsonl; AUD=data/train/dev
for sid in W3 W4 W1 W5; do
  python baseline/run_qwen3_asr.py --config participants/$sid.json --manifest $MAN --audio-root $AUD --out-dir runs/dev_$sid --no-latency 2>&1 | grep -E "^[0-9]+/|done|Error" || true
  python evaluation/evaluate.py --config participants/$sid.json --manifest $MAN --predictions runs/dev_$sid/predictions.jsonl --out results/dev_$sid.json --hardware "$GPU"
done
python - "$HF_REPO" <<'PY'
import os, sys
from huggingface_hub import HfApi
api = HfApi(); repo = sys.argv[1]
api.upload_folder(folder_path='results', repo_id=repo, path_in_repo='eval/results', allow_patterns=['dev_W*.json'])
api.upload_folder(folder_path='runs', repo_id=repo, path_in_repo='eval/runs', allow_patterns=['dev_W*/predictions.jsonl'])
if os.path.exists('w4.log'):
    api.upload_file(path_or_fileobj='w4.log', path_in_repo='eval/w4.log', repo_id=repo)
print('backed up to', repo)
PY
echo "== $(date) W4_DONE"
