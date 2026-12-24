"""Per-view forward time and peak GPU memory of inference runs (for the paper's efficiency table).

    rec = PerfRecorder(out_root / "perf", {"views": 5})
    with rec.measure() as m:           # cuda.synchronize() on both sides
        out = model(batch)
    rec.log(scene, ref, H, W, m)       # appends to perf/<scene with / -> __>.jsonl

What is timed is the network forward only (DA3 included, since it runs inside the network) — no
image loading, no CPU->GPU copy of the batch, no saving. The first forward of a process is
flagged ``warmup`` (cuDNN / allocator start-up) and left out of the summary. Peak memory is
reset before every forward: ``alloc`` = tensors (max_memory_allocated), ``reserved`` = what the
caching allocator held (closer to nvidia-smi, which adds the CUDA context on top).

    python -m utils.infer_perf log/tnt/XXX/perf      # (re)build perf_summary.{json,csv}
"""
from __future__ import annotations

import csv
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

GIB = 2 ** 30


class PerfRecorder:
    def __init__(self, root, meta: dict) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cuda = torch.cuda.is_available()
        self.meta = dict(meta, gpu=torch.cuda.get_device_name(0) if self.cuda else "cpu", torch=torch.__version__)
        self.first = True

    @contextmanager
    def measure(self):
        m: dict = {}
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        yield m
        if self.cuda:
            torch.cuda.synchronize()
        m["forward_s"] = time.perf_counter() - t
        if self.cuda:
            m["alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
            m["reserved_gib"] = torch.cuda.max_memory_reserved() / GIB

    def log(self, scene: str, ref: int, H: int, W: int, m: dict) -> None:
        row = {"scene": scene, "ref": int(ref), "H": int(H), "W": int(W), **self.meta, **m, "warmup": self.first}
        self.first = False
        with open(self.root / f"{scene.replace('/', '__')}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


def model_params(model) -> dict:
    n = lambda ps: int(sum(p.numel() for p in ps))
    frozen = [p for k, p in model.named_parameters() if k.startswith(("da3_sva.da3.", "dino_sva.dino."))]
    return {"total": n(model.parameters()), "frozen_backbone": n(frozen),
            "trained": n(model.parameters()) - n(frozen)}


def summarize(root) -> list[dict]:
    root = Path(root)
    groups: dict[tuple, list] = {}
    for f in sorted(root.glob("*.jsonl")):
        last = {}                                        # a re-run view replaces its earlier row
        for line in f.read_text().splitlines():
            r = json.loads(line)
            last[r["ref"]] = r
        for r in last.values():
            key = (r["scene"], r["H"], r["W"], r["views"], r["gpu"])
            groups.setdefault(key, []).append(r)
    rows = []
    every: dict[tuple, list] = {}
    for key, rs in groups.items():
        every.setdefault(key[1:], []).extend(rs)
    for key, rs in [*groups.items(), *((("ALL",) + k, v) for k, v in every.items())]:
        t = np.array([r["forward_s"] for r in rs if not r["warmup"]] or [r["forward_s"] for r in rs])
        rows.append(dict(zip(("scene", "H", "W", "views", "gpu"), key)) | {
            "n": len(rs), "forward_s_mean": round(float(t.mean()), 4),
            "forward_s_median": round(float(np.median(t)), 4), "forward_s_std": round(float(t.std()), 4),
            "peak_alloc_gib": round(max(r.get("alloc_gib", 0.0) for r in rs), 3),
            "peak_reserved_gib": round(max(r.get("reserved_gib", 0.0) for r in rs), 3)})
    if rows:
        (root.parent / "perf_summary.json").write_text(json.dumps(rows, indent=2))
        with open(root.parent / "perf_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in summarize(sys.argv[1]):
        print(r)
