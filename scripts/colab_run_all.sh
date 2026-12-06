#!/bin/bash
# Run baselines / participant systems end to end on Colab and keep progress on Drive.
#   SYSTEMS="B2 B3 B4" nohup bash scripts/colab_run_all.sh > overnight.log 2>&1 &
#   SYSTEMS="S1 S2"    nohup bash scripts/colab_run_all.sh > s1.log 2>&1 &      # participants/S1.json, S2.json
#   SET=campus SYSTEMS="B4 S1" nohup bash scripts/colab_run_all.sh > campus.log 2>&1 &   # TTS scenario set -> results/campus/
#   SET=campus2 ...                                                                  # same set, 2.5 s trailing pad -> results/campus2/
# Re-running after a crash continues from Drive: finished systems are skipped,
# an interrupted system resumes from its partial predictions/latency files.
set -u
cd "$(dirname "$0")/.."
SYSTEMS="${SYSTEMS:-B1 B2 B3 B4}"          # baseline ids (baseline/configs/) or participant ids (participants/)
config_of() { if [ -f "baseline/configs/$1.json" ]; then echo "baseline/configs/$1.json"; else echo "participants/$1.json"; fi; }
SAVE="${SAVE:-/content/drive/MyDrive/campusvoice-rt}"
HW="${HW:-NVIDIA L4}"
SET="${SET:-main}"                          # main (ranked set) or campus (data/eval/manifest_campus.jsonl, unranked)
if [ "$SET" = main ]; then MANIFEST=data/eval/manifest.jsonl; RUNS=runs; RESULTS=results
else MANIFEST=data/eval/manifest_$SET.jsonl; RUNS=runs/$SET; RESULTS=results/$SET; fi
mkdir -p "$SAVE/$RUNS" "$SAVE/$RESULTS" "$RUNS" "$RESULTS"

sync_to_drive() { cp -r runs/. "$SAVE/runs/" 2>/dev/null; cp "$RESULTS"/*.json "$SAVE/$RESULTS/" 2>/dev/null; }
# background: copy partial progress every 10 minutes
( while true; do sleep 600; sync_to_drive; echo "[sync $(date +%H:%M)]"; done ) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null' EXIT

for sid in $SYSTEMS; do
  if [ -f "$SAVE/$RESULTS/$sid.json" ]; then echo "== $sid already done (Drive)"; cp "$SAVE/$RESULTS/$sid.json" "$RESULTS/"; cp -r "$SAVE/$RUNS/$sid" "$RUNS/" 2>/dev/null; continue; fi
  if [ -d "$SAVE/$RUNS/$sid" ] && [ ! -f "$RUNS/$sid/predictions.jsonl" ]; then cp -r "$SAVE/$RUNS/$sid" "$RUNS/"; fi
  cfg=$(config_of "$sid"); [ -f "$cfg" ] || { echo "== $sid: no config"; exit 1; }
  echo "== $sid start $(date) ($cfg)"
  python baseline/run_qwen3_asr.py --config "$cfg" --manifest "$MANIFEST" \
      --audio-root data/eval --out-dir "$RUNS/$sid" --resume || { echo "== $sid FAILED"; sync_to_drive; exit 1; }
  python evaluation/evaluate.py --config "$cfg" --manifest "$MANIFEST" \
      --predictions "$RUNS/$sid/predictions.jsonl" --latency "$RUNS/$sid/latency.jsonl" \
      --env "$RUNS/$sid/environment.json" --hardware "$HW" --out "$RESULTS/$sid.json" || exit 1
  sync_to_drive
  echo "== $sid done $(date)"
done

if [ "$SET" = main ] && [ ! -f "$SAVE/results/jitter_B2.json" ] && [ -f runs/B2/latency.jsonl ]; then
  echo "== jitter check start $(date)"
  python baseline/run_qwen3_asr.py --config baseline/configs/B2.json --manifest data/eval/manifest.jsonl \
      --audio-root data/eval --out-dir runs/jitter_B2 --limit 200 --repeats 3 --resume
  python evaluation/jitter_check.py --single runs/B2/latency.jsonl --repeated runs/jitter_B2/latency.jsonl --out results/jitter_B2.json
  sync_to_drive
fi
echo ALL_DONE
