"""basal-bench, unchanged, with the decisions of every mode saved for pairwise comparison.

  python bench_dump.py OUT_PREFIX [basal-bench arguments ...]   ->  OUT_PREFIX.<mode>.json per mode

BENCH_CHUNK (default 32, as basal-bench): questions per run_shared call for the decisions.
BENCH_NOTIME=1: skip basal-bench's latency and throughput timings (decisions only).
With the defaults, basal-bench's own measure() runs and its printed agreement is the tool's own number."""
import json
import math
import os
import sys

import basal.bench as bench

prefix = sys.argv.pop(1)
after = sys.argv[sys.argv.index("--modes") + 1:]
modes = after[: next((i for i, x in enumerate(after) if x.startswith("--")), len(after))]
CHUNK = int(os.environ.get("BENCH_CHUNK", "32"))
NOTIME = os.environ.get("BENCH_NOTIME") == "1"
original = bench.measure
calls = [0]


def measure(be, groups, lat_n):
    if CHUNK == 32 and not NOTIME:
        dec, r = original(be, groups, lat_n)
    else:
        res = []
        for i in range(0, len(groups), CHUNK):
            res += be.run_shared([(g[2], g[3]) for g in groups[i: i + CHUNK]])
        dec = bench.decisions(groups, res)
        r = dict(lat1_ms=math.nan, lat2_ms=math.nan, lat2_p95_ms=math.nan, dec_s=math.nan)
    mode = modes[calls[0]]
    calls[0] += 1
    with open(f"{prefix}.{mode}.json", "w", encoding="utf-8") as f:
        json.dump(dict(mode=mode, chunk=CHUNK, decisions=[dict(id=g[0]["id"], gold=g[0].get("gold"), p=d)
                                                         for g, d in zip(groups, dec)]), f)
    return dec, r


bench.measure = measure
sys.exit(bench.main())
