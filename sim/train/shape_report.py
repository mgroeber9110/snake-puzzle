"""Table of the shape search results (docs/real-tasks.md, section 4.10).

    python train/shape_report.py detail|robust     # reads runs/shapes/{detail,robust}_*.jsonl
"""

import glob
import json
import sys
from collections import defaultdict

import numpy as np

from shape_search import worst_heading

rows = defaultdict(dict)
for f in glob.glob(f"runs/shapes/{sys.argv[1]}_*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        rows[r["kind"] or r["shape"]][r["rest"] if sys.argv[1] == "detail" else json.dumps(r["physics"])] = r
out = []
for name, v in rows.items():
    v = [v[k] for k in sorted(v, key=str)]
    wh = [worst_heading(r["spins"]) for r in v]
    out.append((-np.mean(wh), name, " ".join(f"{r['best']:4.1f}" for r in v), " ".join(f"{x:4.1f}" for x in wh),
                1 - sum(r["ok"] for r in v) / max(1, sum(r["tried"] for r in v))))
if sys.argv[1] == "robust":
    print("settings:", " ".join(sorted({json.dumps(json.loads(k)) for v in rows.values() for k in v})))
for m, name, b, w, fail in sorted(out):
    print(f"{name:44} best {b}   worst heading {w}  mean {-m:.2f}   failed spins {100 * fail:.0f} %")
