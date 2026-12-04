"""Batch-to-stream factor: CER of a streaming system divided by the CER of the same model run offline.

    python evaluation/stream_factor.py                       # default pairs, results/
    python evaluation/stream_factor.py --pairs B4:B2 N1:N0 --results results

1.0 = streaming costs no accuracy; 1.2 = 20% more errors than the batch pass. Both runs go through the
simulator, so each CER already includes its endpointer's early cuts; a pair should differ only in how
the recognizer is driven (the default pairs do, up to the text-aware silence wait of the streaming side).
Pairs with a missing results file are skipped. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os

CONDITIONS = ["clean", "snr20", "snr10", "snr5", "snr0"]
NOISY = CONDITIONS[1:]
# streaming : batch
DEFAULT_PAIRS = ["B3:B1", "B4:B2", "W2:W1", "V1:V0", "N1:N0"]


def factor(stream: dict, batch: dict) -> dict:
    """Per-condition and noisy-average CER ratio from two results/*.json objects."""
    def cer(r, c):
        return r["cond"][c]["cer"]

    def ratio(a, b):
        return round(a / b, 3) if b else None

    out = {c: ratio(cer(stream, c), cer(batch, c)) for c in CONDITIONS}
    out["noisy"] = ratio(sum(cer(stream, c) for c in NOISY), sum(cer(batch, c) for c in NOISY))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS, help="STREAM:BATCH system ids")
    ap.add_argument("--out", default=None, help="write the table as JSON")
    args = ap.parse_args(argv)

    def load(sid):
        path = os.path.join(args.results, f"{sid}.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    table = {}
    print(f"{'stream':>7s} {'batch':>6s} " + " ".join(f"{c:>6s}" for c in CONDITIONS + ["noisy"]))
    for pair in args.pairs:
        s_id, b_id = pair.split(":")
        s, b = load(s_id), load(b_id)
        if s is None or b is None:
            print(f"{s_id:>7s} {b_id:>6s}  (no results yet)")
            continue
        table[pair] = factor(s, b)
        print(f"{s_id:>7s} {b_id:>6s} " + " ".join(f"{table[pair][c]:6.2f}" for c in CONDITIONS + ["noisy"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=2)


if __name__ == "__main__":
    main()
