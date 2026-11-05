"""Pairwise agreement of basal-bench decision files (bench_dump.py output).

  python3 compare.py u32.eager.json u32.strix.json u1.eager.json u1.strix.json f32.strix.json

A decision is one item (one question); its answer is the option with the highest two-order-averaged probability.
Per pair: decisions with a different answer (flips), agreement with its 95% Wilson interval, decisions with every
probability equal, and the largest top-two margin of the first file among the flips. Then accuracy against gold."""
import json
import math
import sys


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return {x["id"]: (x["p"], x["gold"]) for x in d["decisions"]}


def top(p):
    return max(range(len(p)), key=p.__getitem__)


def margin(p):
    s = sorted(p, reverse=True)
    return s[0] - s[1]


files = sys.argv[1:]
data = {f: load(f) for f in files}
print(f"{'reference':<16} {'other':<16} {'flips':>5} {'agreement':>9} {'95% interval':>17} {'bit-identical':>13} "
      f"{'max ref margin of a flip':>24}")
for i, a in enumerate(files):
    for b in files[i + 1:]:
        A, B = data[a], data[b]
        keys = [k for k in A if k in B]
        flips = [k for k in keys if top(A[k][0]) != top(B[k][0])]
        same = sum(A[k][0] == B[k][0] for k in keys)
        lo, hi = wilson(len(keys) - len(flips), len(keys))
        mm = max((margin(A[k][0]) for k in flips), default=0.0)
        print(f"{a:<16} {b:<16} {len(flips):5d} {1 - len(flips) / len(keys):9.4f} {lo:8.4f}-{hi:.4f} "
              f"{same:9d}/{len(keys)} {mm:24.3f}")
print()
for f in files:
    D = data[f]
    print(f"{f:<16} accuracy {sum(top(p) == g for p, g in D.values()) / len(D):.4f} on {len(D)}")
