"""Tanks-and-Temples fusion with MonoMVSNet's own code, on this repo's per-view NPZ depth caches.

    python scripts/fuse_tnt_monomvsnet.py --depth-root log/eval_lape_s2_mix/depth \
        --tt-root /home/william/project/dataset/TankandTemples --out log/eval_lape_s2_mix/fuse_monomvsnet

The fusion is not reimplemented here: filter_depth, check_geometric_consistency,
reproject_with_depth, read_pair_file and the per-scene tables (s_all, conf_all, dist_all,
rel_diff_all, fusion_view) are executed from third_party/monomvsnet/test_dypcd_tnt_{inter,adv}.py,
which are the upstream files (commit 0485818) byte for byte. This file only supplies
  - the readers and the PLY writer: depth / confidence / image / camera come from
    <depth-root>/<split>/<Scene>/<view>.npz instead of MonoMVSNet's .pfm / .jpg / _cam.txt, and the
    PLY is written without the plyfile package (same bytes);
  - speed: reference views are fused in blocks by several processes and the blocks are joined in
    order, so the PLY is the one a single pass writes;
  - one memory fix: the two ``np.array([tuple(v) ...])`` lines are vectorised (same f4 / u1 casts).

Pairs: new_pair.txt (19 sources per view, the first 10 are pair.txt's), as in MonoMVSNet. A view that
pair.txt gives no source (Temple 99) is missing from depth inferred with pair.txt, and is then left
out; any other view missing from the cache is an error.

Confidence is the one part that cannot be MonoMVSNet's: its thresholds were set for its own network.
Its definition (product of the four stage maxima) lets 0-2 % of our Intermediate pixels through (two views per scene, half resolution),
probably because our stage 1 has 48 candidates. ``conf`` in the cache is the same
four-stage product with the mass within +-1 bin of each maximum, and is used with MonoMVSNet's
thresholds. MonoMVSNet uses stage 4 alone (> 0.8) for Lighthouse; about 0.1 % of our pixels pass
that, so Lighthouse uses ``conf`` as well (--lighthouse-conf conf_last restores the original).

Output: <out>/ply/<Scene>.ply and fusion_manifest.json (what scripts/tnt_submission.py pack reads).
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import math
import os
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "monomvsnet"
SPLIT_FILE = {"intermediate": "test_dypcd_tnt_inter.py", "advanced": "test_dypcd_tnt_adv.py"}
SCENES = {"intermediate": ("Family", "Francis", "Horse", "Lighthouse", "M60", "Panther", "Playground", "Train"),
          "advanced": ("Auditorium", "Ballroom", "Courtroom", "Museum", "Palace", "Temple")}
TABLES = ("s_all", "conf_all", "dist_all", "rel_diff_all", "fusion_view")
FUNCS = ("read_pair_file", "reproject_with_depth", "check_geometric_consistency", "filter_depth")
VECTORISED = {
    "vertexs = np.array([tuple(v) for v in vertexs], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])":
        "vertexs = _to_struct(vertexs, [('x', 'f4'), ('y', 'f4'), ('z', 'f4')])",
    "vertex_colors = np.array([tuple(v) for v in vertex_colors], "
    "dtype=[('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])":
        "vertex_colors = _to_struct(vertex_colors, [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])",
}


def _to_struct(a, dtype):
    import numpy as np
    out = np.empty(len(a), dtype=dtype)
    for k, (name, _) in enumerate(dtype):
        out[name] = a[:, k]
    return out


class PlyElement:
    """The two plyfile calls filter_depth makes, for environments without that package."""
    TYPES = {"<f4": "float", "|u1": "uchar"}

    def __init__(self, data, name):
        self.data, self.name = data, name

    describe = classmethod(lambda cls, data, name: cls(data, name))


class PlyData:
    def __init__(self, elements):
        self.el, = elements

    def write(self, path):
        d = self.el.data
        props = "".join(f"property {PlyElement.TYPES[t]} {n}\n" for n, t in d.dtype.descr)
        with open(path, "wb") as f:
            f.write(f"ply\nformat binary_little_endian 1.0\nelement {self.el.name} {len(d)}\n{props}end_header\n".encode())
            d.tofile(f)


def upstream(split: str, vectorise: bool = True) -> dict:
    """Namespace holding MonoMVSNet's tables and fusion functions (its argparse / model code is not run)."""
    import cv2
    import numpy as np
    src = (UPSTREAM / SPLIT_FILE[split]).read_text()
    if vectorise:
        for old, new in VECTORISED.items():
            if src.count(old) != 1:
                raise RuntimeError(f"{SPLIT_FILE[split]} is not the expected upstream file")
            src = src.replace(old, new)
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in FUNCS)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in TABLES)]
    if len(keep) != len(FUNCS) + len(TABLES):
        raise RuntimeError(f"{SPLIT_FILE[split]}: fusion code not found")
    ns = {"np": np, "cv2": cv2, "os": os, "math": math, "PlyData": PlyData, "PlyElement": PlyElement,
          "_to_struct": _to_struct, "print": lambda *a, **k: None}
    exec(compile(ast.Module(keep, []), str(UPSTREAM / SPLIT_FILE[split]), "exec"), ns)
    return ns


def drop(pairs: list, skip: set) -> list:
    return [(r, [s for s in ss if s not in skip]) for r, ss in pairs if r not in skip]


def fuse_block(job) -> dict:
    """filter_depth on reference views [lo, hi) of one scene -> a partial PLY."""
    split, scene, depth_dir, pair_dir, skip, ckey, lo, hi, work, mask_dir, vectorise = job
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    ns = upstream(split, vectorise)
    npz = lambda path: np.load(Path(depth_dir) / f"{int(Path(path).name[:8]):08d}.npz")

    @lru_cache(maxsize=40)
    def geometry(view: str):
        with npz(view) as z:
            return z["depth"].astype(np.float32), z["K"].astype(np.float32), z["E"].astype(np.float32)

    def read_pfm(path):
        name = Path(path).name[:8]
        if Path(path).parent.name == "depth_est":
            return geometry(name)[0], 1.0
        with npz(name) as z:
            return z[ckey].astype(np.float32), 1.0

    def read_img(path):
        with npz(path) as z:
            return z["image"].astype(np.float32) / 255.

    stats: dict[str, list] = {"photo": [], "geo": [], "final": []}

    def save_mask(path, mask):
        stats[Path(path).stem.split("_")[1]].append(float(mask.mean()))
        if mask_dir:
            cv2.imwrite(str(Path(mask_dir) / Path(path).name), mask.astype(np.uint8) * 255)

    read_pairs = ns["read_pair_file"]
    ns.update(read_pfm=read_pfm, read_img=read_img, save_mask=save_mask,
              read_camera_parameters=lambda p: geometry(Path(p).name[:8])[1:],
              read_pair_file=lambda p: drop(read_pairs(p), skip)[lo:hi])
    out = Path(work) / f"{lo:05d}.ply"
    folder = str(Path(work) / scene)                 # only its basename (the scene) is used
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ns["filter_depth"](str(pair_dir), folder, folder, str(out))
    return {"ply": str(out), **stats}


def ply_body(path: Path) -> tuple[bytes, int, int]:
    """(header without the vertex count, vertex count, body offset)"""
    with open(path, "rb") as f:
        head, n = b"", 0
        while not head.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise RuntimeError(f"{path}: no PLY header")
            if line.startswith(b"element vertex"):
                n, line = int(line.split()[2]), b"element vertex %d\n"
            head += line
        return head, n, f.tell()


def join(parts: list[Path], out: Path) -> int:
    info = [ply_body(p) for p in parts]
    if len({h for h, _, _ in info}) != 1:
        raise RuntimeError("partial PLYs have different headers")
    total, tmp = sum(n for _, n, _ in info), out.with_suffix(".ply.part")
    with open(tmp, "wb") as f:
        f.write(info[0][0] % total)
        for p, (_, _, off) in zip(parts, info):
            with open(p, "rb") as g:
                g.seek(off)
                shutil.copyfileobj(g, f, 1 << 24)
    tmp.replace(out)
    return total


def check_scene(split: str, depth_dir: Path, pair_dir: Path, scene_dir: Path) -> tuple[int, set]:
    """(reference views, views to leave out). A missing view would silently thin the cloud."""
    read = upstream(split)["read_pair_file"]
    pairs = read(str(pair_dir / "new_pair.txt"))
    need = {r for r, _ in pairs} | {s for _, ss in pairs for s in ss}
    have = {int(f.stem) for f in depth_dir.glob("*.npz") if f.stem.isdigit()}
    inferred = {r for r, _ in read(str(scene_dir / "pair.txt"))}
    missing, skip = sorted((need & inferred) - have), need - inferred - have
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(need)} views not in {depth_dir} (e.g. {missing[:5]})")
    bad = [v for v in sorted(need - skip) if not zipfile.is_zipfile(depth_dir / f"{v:08d}.npz")]
    if bad:
        raise ValueError(f"{len(bad)} damaged NPZ (e.g. {bad[:5]})")
    return len(drop(pairs, skip)), skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depth-root", required=True, help="has <split>/<Scene>/<view>.npz")
    p.add_argument("--tt-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pair-root", default=None, help="has <split>/<Scene>/new_pair.txt (default: <tt-root>/new_pair)")
    p.add_argument("--lighthouse-conf", choices=["conf", "conf_last"], default="conf")
    p.add_argument("--scenes", nargs="*", default=None, help="split/Scene (default: the 14 test scenes)")
    p.add_argument("--workers", type=int, default=8, help="processes; see the RSS note in the sbatch script")
    p.add_argument("--block", type=int, default=12, help="reference views per block")
    p.add_argument("--save-masks", action="store_true", help="<out>/mask/<Scene>/<view>_{photo,geo,final}.png")
    p.add_argument("--overwrite", action="store_true", help="fuse again scenes that already have a PLY")
    a = p.parse_args()
    scenes = a.scenes or [f"{k}/{s}" for k, v in SCENES.items() for s in v]
    a.pair_root = a.pair_root or str(Path(a.tt_root) / "new_pair")
    out = Path(a.out)
    (out / "ply").mkdir(parents=True, exist_ok=True)
    mpath = out / "ply" / "fusion_manifest.json"
    rows = {r["scan"]: r for r in json.loads(mpath.read_text())["scenes"]} if mpath.is_file() else {}

    todo, bad = [], []
    for s in scenes:
        split, scene = s.split("/")
        if not a.overwrite and scene in rows and (out / "ply" / f"{scene}.ply").is_file():
            print(f"[mono-fuse] skip {s} (already fused)")
            continue
        depth_dir, pair_dir = (Path(a.depth_root) / s).resolve(), (Path(a.pair_root) / s).resolve()
        ckey = a.lighthouse_conf if scene == "Lighthouse" else "conf"
        try:
            n, skip = check_scene(split, depth_dir, pair_dir, Path(a.tt_root) / s)
            todo.append((split, scene, depth_dir, pair_dir, n, skip, ckey))
            lim = {t: v[scene] for t, v in upstream(split).items() if t in TABLES}
            print(f"[mono-fuse] {s:24s} {n} views, {ckey} > {lim['conf_all']}, "
                  f"dist < i x {lim['dist_all']:g}, rel < i / {1 / lim['rel_diff_all']:.0f}, "
                  f"i from {lim['s_all']}, fusion_view {lim['fusion_view']}"
                  + (f", without never-inferred views {sorted(skip)}" if skip else ""))
        except (OSError, ValueError) as e:
            bad.append(s)
            print(f"[mono-fuse] !! {s}: {e}")

    with ProcessPoolExecutor(max_workers=max(a.workers, 1)) as ex:
        for split, scene, depth_dir, pair_dir, n, skip, ckey in todo:
            t0, mask_dir = time.time(), None
            if a.save_masks:
                mask_dir = out / "mask" / scene
                mask_dir.mkdir(parents=True, exist_ok=True)
            for old in out.glob(f".{scene}_*"):                  # blocks left by a killed job
                shutil.rmtree(old, ignore_errors=True)
            with tempfile.TemporaryDirectory(prefix=f".{scene}_", dir=out) as work:
                jobs = [(split, scene, str(depth_dir), str(pair_dir), skip, ckey, lo, min(lo + a.block, n), work,
                         mask_dir and str(mask_dir), True) for lo in range(0, n, a.block)]
                res = list(ex.map(fuse_block, jobs))
                points = join([Path(r["ply"]) for r in res], out / "ply" / f"{scene}.ply")
            ns = upstream(split)
            mean = {k: sum(sum(r[k]) for r in res) / n for k in ("photo", "geo", "final")}
            rows[scene] = {"scan": scene, "views": sum(len(r["final"]) for r in res), "points": points,
                           "conf_key": ckey, "pair": "new_pair.txt", "left_out": sorted(skip), **mean,
                           "params": {t: ns[t][scene] for t in TABLES}, "depth_dir": str(depth_dir),
                           "seconds": round(time.time() - t0, 1)}
            mpath.write_text(json.dumps({
                "timestamp": datetime.datetime.now().astimezone().isoformat(),
                "fusion": {"method": "MonoMVSNet test_dypcd_tnt_{inter,adv}.py @ 0485818"},
                "scenes": list(rows.values())}, indent=2))
            print(f"[mono-fuse] {scene}: {points:,} pts  photo/geo/final = {mean['photo']:.3f}/{mean['geo']:.3f}/"
                  f"{mean['final']:.3f}  {rows[scene]['seconds']}s", flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} scene(s) not fused: {' '.join(bad)}")


if __name__ == "__main__":
    main()
