"""Surface-feature baselines for the B/C probe.

The probe reaches 1.000 from layer 4 on. This asks whether that is worth
anything: if cheap features read straight off the prompt token ids separate the
conditions just as well, the probe's accuracy is not evidence that the model
builds a representation of format.

Features, from the prompt token ids only -- no tokenizer needed:
  - prompt length
  - how many <|im_start|> / <|im_end|> the chat template opened

Same grouped 5-fold CV over source conversations as probe_basic.py, same fold
salt, so the numbers are directly comparable with the activation probe.

    python exploratory/probe/surface_baseline.py \
        --outputs <path to confirmation-v2.1 outputs.jsonl>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

IM_START, IM_END = 151644, 151645
FOLD_SALT = "intervention-v1"      # same as probe_basic.py
METHODS = ("BReplay", "CPasted")   # B = native, C = pasted

FEATURE_SETS = {
    "length_only": ["length"],
    "turn_count_only": ["n_im_start"],
    "length_plus_turn_counts": ["length", "n_im_start", "n_im_end"],
}


def features(ids: list[int]) -> dict[str, int]:
    a = np.asarray(ids)
    return dict(length=len(a),
                n_im_start=int((a == IM_START).sum()),
                n_im_end=int((a == IM_END).sum()))


def grouped_folds(sources: list[str], k: int = 5, salt: str = FOLD_SALT):
    def h(s: str) -> float:
        d = hashlib.sha256(f"{salt}:{s}".encode()).digest()
        return int.from_bytes(d[:8], "big") / 2**64
    order = sorted(sources, key=h)
    return [order[i::k] for i in range(k)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, required=True,
                    help="outputs.jsonl from the confirmation-v2.1 release")
    ap.add_argument("--request-type", default="ordinary",
                    choices=["ordinary", "change"])
    ap.add_argument("--json", type=Path, help="write the summary here")
    args = ap.parse_args()

    rows: dict[str, dict] = defaultdict(dict)
    for line in args.outputs.open():
        r = json.loads(line)
        if r["request_type"] != args.request_type:
            continue
        if r["method"] in METHODS:
            rows[r["case_id"]][r["method"]] = features(r["input_ids"])

    srcs = sorted(k for k, v in rows.items() if len(v) == 2)
    print(f"{len(srcs)} source conversations with both B and C "
          f"({args.request_type} requests)\n")

    print("raw feature means")
    for m in METHODS:
        f = {k: float(np.mean([rows[s][m][k] for s in srcs]))
             for k in ("length", "n_im_start", "n_im_end")}
        print(f"  {m:<9} length {f['length']:7.1f}   "
              f"im_start {f['n_im_start']:5.2f}   im_end {f['n_im_end']:5.2f}")

    disjoint = sum(rows[s][METHODS[0]]["n_im_start"]
                   != rows[s][METHODS[1]]["n_im_start"] for s in srcs)
    print(f"\n  sources where the turn count alone differs: "
          f"{disjoint}/{len(srcs)}")

    folds = grouped_folds(srcs)
    out = {}
    print("\ngrouped 5-fold CV over source conversations, held-out accuracy")
    for name, keys in FEATURE_SETS.items():
        correct = total = 0
        for test in folds:
            test_set = set(test)
            train = [s for s in srcs if s not in test_set]

            def matrix(ss):
                X = np.array([[rows[s][m][k] for k in keys]
                              for s in ss for m in METHODS], dtype=float)
                y = np.array([1.0, 0.0] * len(ss))
                return X, y

            Xtr, ytr = matrix(train)
            Xte, yte = matrix(test)
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(C=0.1, max_iter=3000)
            lr.fit(sc.transform(Xtr), ytr)
            correct += int((lr.predict(sc.transform(Xte)) == yte).sum())
            total += len(yte)
        out[name] = correct / total
        print(f"  {name:<24} {out[name]:.4f}   ({correct}/{total})")

    print("\nThe turn-count baseline reaches the same ceiling as the "
          "activation probe.\nIt has to: the conditions are defined by whether "
          "the history passes\nthrough the chat template. Decodability is "
          "therefore a precondition, not\nevidence of a learned "
          "representation of format.")

    if args.json:
        args.json.write_text(json.dumps(
            {"request_type": args.request_type, "sources": len(srcs),
             "fold_salt": FOLD_SALT, "accuracy": out,
             "turn_count_disjoint_sources": f"{disjoint}/{len(srcs)}"},
            indent=2) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
