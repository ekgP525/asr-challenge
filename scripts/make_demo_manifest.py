"""Build data/eval/manifest_demo.jsonl: the utterances used by the demo clips.

A subset of manifest_campus2.jsonl (2.5 s trailing pad), all five conditions per utterance,
so evaluate.py and colab_run_all.sh work unchanged:
    python scripts/make_demo_manifest.py
    SET=demo SYSTEMS="B4 S1b S3b S5 W3 N1 V1" bash scripts/colab_run_all.sh   # -> runs/demo/, results/demo/
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/eval/manifest_campus2.jsonl"
OUT = ROOT / "data/eval/manifest_demo.jsonl"

# source_id -> why it is in the demo set
PICKS = {
    "R01": "clean reference: short question, recognized in every condition",
    "L01": "mid-sentence pause after '싶은데,' (endpointer scenes)",
    "D03": "long utterance with a pause after '학점인데,' (early cut)",
    "A03": "pause after '잃어버렸는데,' (early cut)",
    "E09": "pause after '바뀌었는데,' (early cut at 0 dB)",
    "R06": "term: 계절학기 (base model vs fine-tuned)",
    "L05": "terms: 휴학, 계절학기 at 5/0 dB",
    "M10": "term: 파란학기",
    "S05": "two sentences: stops after the first '-습니다.'",
    "G04": "speech missed at 5/0 dB",
}

if __name__ == "__main__":
    rows = [json.loads(line) for line in SRC.open(encoding="utf-8")]
    keep = [r for r in rows if r["source_id"] in PICKS]
    assert len(keep) == len(PICKS) * 5, len(keep)
    with OUT.open("w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(keep)} files, {len(PICKS)} utterances")
