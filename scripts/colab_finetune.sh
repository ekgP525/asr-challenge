#!/bin/bash
# Fine-tune Qwen3-ASR on the CampusVoice-RT training set (Colab A100) and publish the checkpoint.
#   MODEL=Qwen/Qwen3-ASR-0.6B HF_REPO=<user>/campusvoice-rt-s3-0.6b nohup bash scripts/colab_finetune.sh > ft.log 2>&1 &
# Prerequisites: data/train/train.jsonl + dev.jsonl (data/scripts/build_train_set.py), `huggingface-cli login`
# (write token) so the checkpoint can be uploaded, qwen-asr installed.
# Each run writes to its own directory ($OUT, default /content/ft/<model>-s3-$RUN). A finished checkpoint in $OUT
# is NOT resumed unless RESUME=1: resuming from a completed run trains for 0 steps and re-uploads the old weights.
# SKIP_TRAIN=1 skips training and only repairs/tests/uploads the last checkpoint in $OUT.
set -eu
cd "$(dirname "$0")/.."
MODEL="${MODEL:-Qwen/Qwen3-ASR-0.6B}"
RUN="${RUN:-$(date +%m%d-%H%M)}"
OUT="${OUT:-/content/ft/$(basename "$MODEL")-s3-$RUN}"
RESUME="${RESUME:-0}"
HF_REPO="${HF_REPO:-}"                 # e.g. ekgP115/campusvoice-rt-s3-0.6b (private); empty = no upload
TRAIN="${TRAIN:-data/train/train.jsonl}"
DEV="${DEV:-data/train/dev/dev.jsonl}"
BS="${BS:-16}"; GA="${GA:-4}"; LR="${LR:-1e-5}"; EPOCHS="${EPOCHS:-2}"
SAVE_STEPS="${SAVE_STEPS:-250}"
SFT_DIR="${SFT_DIR:-/content/Qwen3-ASR}"

if [ ! -f "$SFT_DIR/finetuning/qwen3_asr_sft.py" ]; then
  git clone --depth 1 https://github.com/QwenLM/Qwen3-ASR.git "$SFT_DIR"
fi
python -c "import flash_attn" 2>/dev/null || echo "note: flash-attn not installed; training uses the default attention (slower, more memory)"
mkdir -p "$OUT"
# The SFT script copies config/processor/tokenizer files from --model_path into every checkpoint with
# os.path.exists(), so a Hub id ("Qwen/...") silently copies nothing. Resolve the base model to a local
# snapshot first (same HF cache that from_pretrained uses, so no extra download).
BASE_LOCAL=$(python - "$MODEL" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
m = sys.argv[1]
print(m if os.path.isdir(m) else snapshot_download(m))
PY
)
echo "== base model files: $BASE_LOCAL"
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  if [ "$RESUME" != 1 ] && ls -d "$OUT"/checkpoint-* >/dev/null 2>&1; then
    echo "ERROR: $OUT already has checkpoints. Set RESUME=1 to continue that run, or use a new RUN/OUT." >&2
    exit 1
  fi
  echo "== train $(date) model=$MODEL out=$OUT bs=$BS ga=$GA lr=$LR epochs=$EPOCHS resume=$RESUME"
  # scripts/sft_patched.py = official script + corrected collator (right padding; see its docstring)
  python scripts/sft_patched.py --sft-dir "$SFT_DIR" \
    --model_path "$BASE_LOCAL" --train_file "$TRAIN" --eval_file "$DEV" --output_dir "$OUT" \
    --batch_size "$BS" --grad_acc "$GA" --lr "$LR" --epochs "$EPOCHS" \
    --save_strategy steps --save_steps "$SAVE_STEPS" --save_total_limit 2 --log_steps 10 \
    --num_workers 4 --resume "$RESUME"
fi
LAST=$(ls -d "$OUT"/checkpoint-* | sort -t- -k2 -n | tail -1)
echo "== last checkpoint: $LAST"
# belt and braces: make sure the checkpoint is self-contained (also repairs checkpoints from older runs)
for fn in config.json generation_config.json preprocessor_config.json processor_config.json tokenizer_config.json \
          tokenizer.json special_tokens_map.json chat_template.json merges.txt vocab.json; do
  [ -f "$LAST/$fn" ] || { [ -f "$BASE_LOCAL/$fn" ] && cp "$BASE_LOCAL/$fn" "$LAST/" && echo "   added $fn"; }
done
# quick sanity: offline transcription of one dev file with the fine-tuned weights
python - "$LAST" "$DEV" <<'PY'
import json, sys, torch
from qwen_asr import Qwen3ASRModel
ckpt, dev = sys.argv[1], sys.argv[2]
row = json.loads(open(dev, encoding="utf-8").readline())
m = Qwen3ASRModel.from_pretrained(ckpt, dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=256)
print("ref:", row["text"].split("<asr_text>")[-1]); print("hyp:", m.transcribe(audio=row["audio"], language="Korean")[0].text)
PY
if [ -n "$HF_REPO" ]; then
  echo "== upload $LAST -> $HF_REPO (private)"
  python - "$LAST" "$HF_REPO" <<'PY'
import sys
from huggingface_hub import HfApi
ckpt, repo = sys.argv[1], sys.argv[2]
api = HfApi(); api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path=ckpt, repo_id=repo, ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "trainer_state.json", "training_args.bin"])
print("uploaded", repo)
PY
fi
echo FT_DONE
