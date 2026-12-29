"""Tanks-and-Temples: check the dataset before a run, pack and check the submission after it.

    python scripts/tnt_submission.py check --tt-root ROOT [--scenes intermediate/Family ...]
    python scripts/tnt_submission.py pack  --tt-root ROOT --ply-dir OUT/ply --out OUT/submission

``check``: every scene has images/, cams_1/, pair.txt and <Scene>.log, a camera for every image,
and the .log poses (camera-to-world) agree with cams_1 — the site aligns the cloud through the
.log, so a cloud fused in another frame scores ~0.

``pack``: one flat folder <Scene>.ply + <Scene>.log, the layout the official
upload_t2_results.py expects (put that script and t2_submission_credentials.txt next to them).
PLYs are hard-linked (copied across file systems). Checks: header / size / finite coordinates,
every usable reference view was fused, and which groups (intermediate 8, advanced 6) are complete.
Exit code 1 if anything is wrong.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.blended_moa import read_cam, read_pair          # noqa: E402
from scripts.build_da3_cache_mvs import TNT_SCENES        # noqa: E402

GROUP_SIZE = {"intermediate": 8, "advanced": 6}
DTYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1"}


def read_log(path: Path) -> dict[int, np.ndarray]:
    rows = [x.split() for x in path.read_text().splitlines() if x.strip()]
    if not rows or len(rows) % 5:
        raise ValueError(f"{path}: {len(rows)} non-empty lines, not 5 per camera")
    poses = {int(rows[i][0]): np.array(rows[i + 1:i + 5], dtype=np.float64) for i in range(0, len(rows), 5)}
    if any(p.shape != (4, 4) for p in poses.values()) or sorted(poses) != list(range(len(poses))):
        raise ValueError(f"{path}: malformed poses or ids not 0..n-1")
    return poses


def usable_refs(sd: Path) -> int:
    """Reference views data/tnt_moa.py keeps: the image exists and so does at least one source."""
    have = {int(f.stem) for f in (sd / "images").glob("*.jpg") if f.stem.isdigit()}
    return sum(r in have and any(s in have for s in srcs) for r, srcs in read_pair(sd / "pair.txt"))


def check_scene(sd: Path) -> str:
    miss = [n for n in ("images", "cams_1", "pair.txt", f"{sd.name}.log") if not (sd / n).exists()]
    if miss:
        raise ValueError(f"missing {', '.join(miss)}")
    have = sorted(int(f.stem) for f in (sd / "images").glob("*.jpg") if f.stem.isdigit())
    poses = read_log(sd / f"{sd.name}.log")
    if not have or have[-1] >= len(poses):
        raise ValueError(f"{len(have)} images (last id {have[-1] if have else None}) but {len(poses)} log poses")
    centres = np.array([p[:3, 3] for p in poses.values()])
    extent = max(float(np.ptp(centres, axis=0).max()), 1e-9)
    dR = dC = 0.0
    for v in have:
        c2w = np.linalg.inv(read_cam(sd / "cams_1" / f"{v:08d}_cam.txt")[1].astype(np.float64))
        dR = max(dR, float(np.abs(c2w[:3, :3] - poses[v][:3, :3]).max()))
        dC = max(dC, float(np.linalg.norm(c2w[:3, 3] - poses[v][:3, 3])) / extent)
    if dR > 1e-3 or dC > 1e-3:
        raise ValueError(f"cams_1 and the .log are different poses (rotation {dR:.1e}, centre/extent {dC:.1e})")
    return f"{len(have)} images, {usable_refs(sd)} refs, {len(poses)} log poses, pose diff {max(dR, dC):.0e}"


def check_ply(path: Path) -> int:
    with open(path, "rb") as f:
        head, n, props = b"", None, []
        while not head.endswith(b"end_header\n"):
            line = f.readline()
            if not line or len(head) > 4096:
                raise ValueError("no PLY header")
            head += line
            t = line.decode("ascii", "replace").split()
            if t[:2] == ["element", "vertex"]:
                n = int(t[2])
            elif t[:1] == ["property"]:
                props.append((t[2], DTYPES[t[1]]))
    if b"format binary_little_endian 1.0" not in head or not n:
        raise ValueError(f"not a binary little-endian PLY with points (n={n})")
    dt = np.dtype(props)
    if path.stat().st_size != len(head) + n * dt.itemsize:
        raise ValueError(f"size {path.stat().st_size} != header + {n} x {dt.itemsize} (truncated?)")
    v = np.memmap(path, dtype=dt, mode="r", offset=len(head), shape=(n,))
    for i in range(0, n, 10_000_000):
        c = v[i:i + 10_000_000]
        if not all(np.isfinite(c[a]).all() for a in "xyz"):
            raise ValueError("non-finite coordinates")
    return n


def link(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "pack"])
    p.add_argument("--tt-root", required=True)
    p.add_argument("--scenes", nargs="*", default=None, help="split/Scene (default: the 14 test scenes)")
    p.add_argument("--ply-dir")
    p.add_argument("--out")
    a = p.parse_args()
    root, scenes, bad, done = Path(a.tt_root), a.scenes or TNT_SCENES, [], {}
    if a.mode == "pack":
        if not (a.ply_dir and a.out):
            p.error("pack needs --ply-dir and --out")
        Path(a.out).mkdir(parents=True, exist_ok=True)
        mf = Path(a.ply_dir) / "fusion_manifest.json"
        fused = {r["scan"]: r for r in json.loads(mf.read_text())["scenes"]} if mf.is_file() else {}
    for s in scenes:
        sd, name = root / s, s.split("/")[-1]
        try:
            if a.mode == "check":
                print(f"[tnt-data] {s:24s} {check_scene(sd)}", flush=True)
                continue
            ply = Path(a.ply_dir) / f"{name}.ply"
            if not ply.is_file():
                raise ValueError(f"no {ply}")
            n, views, want = check_ply(ply), fused.get(name, {}).get("views"), usable_refs(sd)
            if views is None or views < want:        # new_pair.txt gives Temple one view more than pair.txt
                raise ValueError(f"fused from {views} views, the scene has {want}")
            read_log(sd / f"{name}.log")
            link(ply, Path(a.out) / f"{name}.ply")
            shutil.copyfile(sd / f"{name}.log", Path(a.out) / f"{name}.log")
            done[s] = {"points": n, "views": views, "mb": round(ply.stat().st_size / 1e6, 1)}
            print(f"[tnt-pack] {s:24s} {n:>13,} pts  {views} views  {done[s]['mb']:>8,.1f} MB", flush=True)
        except (ValueError, OSError, KeyError) as e:
            bad.append(s)
            print(f"[tnt-{a.mode}] !! {s}: {e}", flush=True)
    if a.mode == "pack":
        (Path(a.out).parent / "submission_manifest.json").write_text(json.dumps(
            {"ply_dir": str(Path(a.ply_dir).resolve()), "fusion": json.loads(mf.read_text())["fusion"]
             if mf.is_file() else None, "scenes": done}, indent=2))
        full = [g for g, k in GROUP_SIZE.items() if sum(s.startswith(g + "/") for s in done) == k]
        print(f"[tnt-pack] {len(done)} scenes -> {a.out}; complete groups: {', '.join(full) or 'none'}")
    if bad:
        raise SystemExit(f"{len(bad)} scene(s) failed: {' '.join(bad)}")


if __name__ == "__main__":
    main()
