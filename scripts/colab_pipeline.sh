#!/bin/bash
# S3 v3 end-to-end on a Colab VM (run from the repo root after `huggingface-cli login`):
#   install -> noise bank -> train set -> truncated pairs -> fine-tune -> dev CER (streaming + offline) -> HF backup
# Every stage is skipped if its output already exists, so re-running after a disconnect continues where it stopped.
# TRAIN_SET=v3 (default): train.jsonl + truncated pairs.  TRAIN_SET=v4: v3 + campus-term TTS speech (voice clone,
# HF dataset ekgP115/campusvoice-rt-train-tts) + its truncated pairs; dev also includes the campus scenario set.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "== $(date) GPU: $GPU"
python -c "import vllm, qwen_asr, silero_vad, datasets" 2>/dev/null ||   pip -q install -U "qwen-asr[vllm]" datasets soundfile librosa silero-vad==6.2.3 huggingface_hub >pip.log 2>&1 || { tail -20 pip.log; exit 1; }
echo "== $(date) packages ready"; python -c "import vllm, qwen_asr, torch; print('torch', torch.__version__, 'vllm', vllm.__version__)"
[ -f data/noise_train_list.csv ] || python data/scripts/build_train_set.py noise --per-category 150
echo "== $(date) noise bank ready"
[ -f data/train/train.jsonl ] || python data/scripts/build_train_set.py speech --workers $(( $(nproc) - 1 ))
echo "== $(date) train set ready: $(wc -l < data/train/train.jsonl) rows, dev $(wc -l < data/train/dev/dev.jsonl)"
[ -f data/train/train_v3.jsonl ] || { python data/scripts/build_prefix_set.py align --batch-size 16; python data/scripts/build_prefix_set.py cut --per-utt 1; }
echo "== $(date) train_v3 ready: $(wc -l < data/train/train_v3.jsonl) rows"
TRAIN_SET="${TRAIN_SET:-v3}"
if [ "$TRAIN_SET" = v4 ] && [ ! -f data/train/train_v4.jsonl ]; then
  if [ ! -f data/train/tts_src/synth.jsonl ]; then
    huggingface-cli download ekgP115/campusvoice-rt-train-tts campus_tts_train.tar.gz --repo-type dataset --local-dir data/train --quiet
    tar xzf data/train/campus_tts_train.tar.gz -C data/train && rm data/train/campus_tts_train.tar.gz
  fi
  [ -f data/train/train_tts.jsonl ] || python data/scripts/synth_tts_train.py mix --workers $(( $(nproc) - 1 ))
  python data/scripts/build_prefix_set.py align --manifest train_tts_manifest.jsonl --batch-size 16
  python data/scripts/build_prefix_set.py cut --manifest train_tts_manifest.jsonl --name train_tts_prefix --merge ''
  python data/scripts/build_prefix_set.py merge --merge train_v4 --merge-parts train.jsonl train_prefix.jsonl train_tts.jsonl train_tts_prefix.jsonl
  echo "== $(date) train_v4 ready: $(wc -l < data/train/train_v4.jsonl) rows"
fi
case "$GPU" in *A100*|*H100*) BS=16; GA=4;; *) BS=8; GA=8;; esac
export MODEL=Qwen/Qwen3-ASR-0.6B HF_REPO=ekgP115/campusvoice-rt-s3-0.6b RUN="$TRAIN_SET" TRAIN="data/train/train_$TRAIN_SET.jsonl" BS GA EPOCHS=2 LR=1e-5
ls -d "/content/ft/Qwen3-ASR-0.6B-s3-$RUN"/checkpoint-* >/dev/null 2>&1 && export RESUME=1   # interrupted run: continue it
grep -q FT_DONE ft.log 2>/dev/null || bash scripts/colab_finetune.sh 2>&1 | tee ft.log | grep --line-buffered -E "^\{|== |\[sft_patched\]|ref:|hyp:|uploaded|FT_DONE|Error|error" || true
grep -q FT_DONE ft.log || { echo "fine-tune did not finish"; tail -30 ft.log; exit 1; }
echo "== $(date) fine-tune done"
MAN=data/train/dev/dev_manifest.jsonl; AUD=data/train/dev
python baseline/run_qwen3_asr.py --config participants/S3.json --manifest $MAN --audio-root $AUD --out-dir runs/dev_S3 --no-latency 2>&1 | grep -E "^[0-9]+/|done|Error" || true
python evaluation/evaluate.py --config participants/S3.json --manifest $MAN --predictions runs/dev_S3/predictions.jsonl --out results/dev_S3.json --hardware "$GPU"
python - <<'PY'
import json
c = json.load(open('participants/S3.json')); c['mode'] = 'offline'; c.pop('streaming', None); c.pop('endpointer', None); c['system_id'] = 'S3off'
json.dump(c, open('runs/S3off.json', 'w'))
PY
python baseline/run_qwen3_asr.py --config runs/S3off.json --manifest $MAN --audio-root $AUD --out-dir runs/dev_S3off --no-latency 2>&1 | grep -E "done|Error" || true
python evaluation/evaluate.py --config runs/S3off.json --manifest $MAN --predictions runs/dev_S3off/predictions.jsonl --out results/dev_S3off.json --hardware "$GPU"
if [ "$TRAIN_SET" = v4 ]; then
  # campus scenario set (TTS, unranked): S3 vs S1b, streaming
  if [ ! -f data/eval/manifest_campus.jsonl ] || [ ! -d data/eval/audio/clean ]; then
    huggingface-cli download ekgP115/campusvoice-rt-eval --repo-type dataset --include manifest.jsonl manifest_campus.jsonl audio.tar.gz --local-dir data/eval --quiet
    tar xzf data/eval/audio.tar.gz -C data/eval && rm data/eval/audio.tar.gz
  fi
  for sid in S3 S1b; do
    python baseline/run_qwen3_asr.py --config participants/$sid.json --manifest data/eval/manifest_campus.jsonl --audio-root data/eval --out-dir runs/dev_campus_$sid --no-latency 2>&1 | grep -E "done|Error" || true
    python evaluation/evaluate.py --config participants/$sid.json --manifest data/eval/manifest_campus.jsonl --predictions runs/dev_campus_$sid/predictions.jsonl --out results/dev_campus_$sid.json --hardware "$GPU"
  done
fi
python - "$TRAIN_SET" <<'PY'
import sys
from huggingface_hub import HfApi
api = HfApi(); repo = 'ekgP115/campusvoice-rt-s3-0.6b'; tag = sys.argv[1]
api.upload_folder(folder_path='results', repo_id=repo, path_in_repo=f'eval/{tag}/results', allow_patterns=['dev_*.json'])
api.upload_folder(folder_path='runs', repo_id=repo, path_in_repo=f'eval/{tag}/runs', allow_patterns=['dev_*/predictions.jsonl'])
api.upload_file(path_or_fileobj='ft.log', path_in_repo=f'eval/{tag}/ft.log', repo_id=repo)
api.upload_file(path_or_fileobj='data/train/train_prefix_manifest.jsonl', path_in_repo=f'eval/{tag}/train_prefix_manifest.jsonl', repo_id=repo)
print('backed up to', repo)
PY
echo "== $(date) PIPELINE_DONE"
