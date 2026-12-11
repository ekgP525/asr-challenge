#!/bin/bash
# Hellcat H14: fine-tune Whisper large-v3-turbo on the participant training set and convert it for faster-whisper.
#   bash scripts/hellcat_whisper_ft.sh [OUT]          (OUT default: runs/hellcat_whisper_ft)
# Uses scripts/whisper_sft.py unchanged except for one line: the model is loaded in float32. On Transformers 5.x
# from_pretrained() keeps the checkpoint's float16 weights by default, AdamW then updates float16 parameters and
# the loss is NaN from the second optimizer step on (Transformers 4.57, the Colab runtime, loads float32).
# Data: data/train/train.jsonl and data/train/dev/dev.jsonl from data/scripts/build_train_set.py (no truncated pairs:
# in H14 Whisper only runs the final pass over the whole utterance). RTX 5090: about 25 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-runs/hellcat_whisper_ft}"
PATCHED=$(mktemp --suffix=.py -p scripts)
trap 'rm -f "$PATCHED"' EXIT
sed 's|WhisperForConditionalGeneration.from_pretrained(last if resumed else args.model)|WhisperForConditionalGeneration.from_pretrained(last if resumed else args.model, dtype=torch.float32)|' \
    scripts/whisper_sft.py > "$PATCHED"
grep -q "dtype=torch.float32" "$PATCHED" || { echo "patch did not apply"; exit 1; }
python "$PATCHED" --model openai/whisper-large-v3-turbo --train data/train/train.jsonl --dev data/train/dev/dev.jsonl \
    --out "$OUT" --bs 16 --ga 2 --lr 1e-5 --epochs 2 --save-steps 400 --dev-rows 200 --grad-checkpoint
ct2-transformers-converter --model "$OUT/final" --output_dir "$OUT/ct2" --copy_files tokenizer.json --quantization float16 --force
# Transformers 5 saves processor_config.json only; faster-whisper reads the 128 mel bins from preprocessor_config.json
python - "$OUT/ct2" <<'PY'
import os, shutil, sys
from huggingface_hub import hf_hub_download
shutil.copy(hf_hub_download("openai/whisper-large-v3-turbo", "preprocessor_config.json"), os.path.join(sys.argv[1], "preprocessor_config.json"))
PY
echo "CTranslate2 model: $OUT/ct2"
