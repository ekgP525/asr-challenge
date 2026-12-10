#!/bin/bash
# End-of-turn classifier: build the training examples and fine-tune, on a Colab GPU runtime.
#   bash scripts/colab_eot.sh            # -> participants/eot_v1.pt
# SHARDS="0 1 2 3" (Zeroth train shards), EPOCHS=4, OUT=participants/eot_v1.pt
set -euo pipefail
cd "$(dirname "$0")/.."
SHARDS=${SHARDS:-"0 1 2 3"}; EPOCHS=${EPOCHS:-4}; OUT=${OUT:-participants/eot_v1.pt}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pip -q install silero-vad soundfile librosa pyarrow
[ -f data/noise_train_list.csv ] && [ -d data/noise_train/event ] || python data/scripts/build_train_set.py noise --per-category 100
mkdir -p data/eot logs
for s in $SHARDS; do
  [ -f data/eot/zeroth$s.npz ] || python scripts/eot_build_data.py --source zeroth --shards $s --out data/eot/zeroth$s.npz > logs/eot_z$s.log 2>&1 &
done
[ -f data/eot/fleurs_train.npz ] || python scripts/eot_build_data.py --source fleurs --split train --out data/eot/fleurs_train.npz > logs/eot_ft.log 2>&1 &
[ -f data/eot/fleurs_dev.npz ] || python scripts/eot_build_data.py --source fleurs --split dev --mixes 5 --dev --out data/eot/fleurs_dev.npz > logs/eot_fd.log 2>&1 &
wait
ls -la data/eot
unset OMP_NUM_THREADS MKL_NUM_THREADS
python scripts/eot_train.py --train data/eot/zeroth*.npz data/eot/fleurs_train.npz --dev data/eot/fleurs_dev.npz --out "$OUT" --epochs "$EPOCHS"
echo EOT_DONE
