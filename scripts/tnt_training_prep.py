"""Tanks-and-Temples *training* scenes -> the MVSNet layout data/tnt_moa.py reads, plus the
camera trajectory (.log) the offline evaluator needs.

The training split (Barn, Caterpillar, Church, Courthouse, Ignatius, Meetingroom, Truck) has
public ground truth but no MVSNet-style cameras, so this runs COLMAP the way the official
toolbox does (python_toolbox/get_colmap_reconstruction.sh: RADIAL, single camera, exhaustive
matching, mapper), undistorts at full resolution and converts:

    <out>/training/<Scene>/images/{k:08d}.jpg         undistorted, k = index in the sorted raw list
    <out>/training/<Scene>/cams_1/{k:08d}_cam.txt      line 12 = depth_min depth_max (T&T convention)
    <out>/training/<Scene>/pair.txt                    MVSNet view selection (theta0 5, sigma 1 / 10)
    <out>/training/<Scene>/<Scene>.log                 cam-to-world per raw image, same order as the
                                                       official <Scene>_COLMAP_SfM.log; unregistered
                                                       images get "k -1 0" + identity (as the toolbox's
                                                       convert_to_logfile.py does: its RANSAC drops them)

    python scripts/tnt_training_prep.py --raw /data/tnt_training_images --out /data/TankandTemples \
        --work /data/tnt_colmap [--scenes Barn Ignatius] [--no-gpu] [--matcher sequential]

--raw/<Scene>/ holds the training image set as downloaded (000001.jpg ...); an "images"
subfolder is also accepted. Each COLMAP step is skipped when its output exists, so the
script resumes. Afterwards:

    python test_tt_moa.py --ckpt ... --tt-root /data/TankandTemples \
        --scenes training/Barn training/Ignatius ... --out log/tnt/XXX
    python scripts/eval_tnt_training.py --gt-root /data/tnt_eval_gt --tt-root /data/TankandTemples \
        --ply-dir log/tnt/XXX/ply
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

TRAIN_SCENES = ["Barn", "Caterpillar", "Church", "Courthouse", "Ignatius", "Meetingroom", "Truck"]
IMG_EXT = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------- COLMAP ----
def run(cmd: list[str]) -> None:
    print("  $ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def raw_image_dir(raw: Path) -> Path:
    return raw / "images" if (raw / "images").is_dir() else raw


def raw_images(raw: Path) -> list[str]:
    names = sorted(p.name for p in raw_image_dir(raw).iterdir() if p.suffix.lower() in IMG_EXT)
    if not names:
        raise SystemExit(f"no images in {raw_image_dir(raw)}")
    return names


def gpu_flag(colmap: str, command: str, old: str, new: str) -> str:
    """COLMAP >= 3.12 renamed Sift{Extraction,Matching}.use_gpu to Feature{Extraction,Matching}.use_gpu."""
    h = subprocess.run([colmap, command, "-h"], capture_output=True, text=True).stdout
    return f"--{old}.use_gpu" if f"{old}.use_gpu" in h else f"--{new}.use_gpu"


def colmap_sfm(args, raw: Path, work: Path) -> Path:
    """Sparse model + full-resolution undistortion, exported as TXT. Returns the dense dir."""
    colmap, gpu = args.colmap, "0" if args.no_gpu else "1"
    ext_gpu = gpu_flag(colmap, "feature_extractor", "SiftExtraction", "FeatureExtraction")
    mat_gpu = gpu_flag(colmap, "exhaustive_matcher", "SiftMatching", "FeatureMatching")
    work.mkdir(parents=True, exist_ok=True)
    db, sparse, dense = work / "database.db", work / "sparse", work / "dense"
    imgs = raw_image_dir(raw)
    if not db.is_file():
        run([colmap, "feature_extractor", "--database_path", db, "--image_path", imgs,
             "--ImageReader.camera_model", "RADIAL", "--ImageReader.single_camera", "1",
             ext_gpu, gpu])
    if not (work / ".matched").is_file():
        if args.matcher == "exhaustive":
            run([colmap, "exhaustive_matcher", "--database_path", db, mat_gpu, gpu])
        else:   # the training sets are video frames: sequential + loop detection is much cheaper
            run([colmap, "sequential_matcher", "--database_path", db, mat_gpu, gpu,
                 "--SequentialMatching.overlap", str(args.overlap)])
        (work / ".matched").touch()
    if not any(sparse.glob("*/images.bin")):
        sparse.mkdir(exist_ok=True)
        run([colmap, "mapper", "--database_path", db, "--image_path", imgs, "--output_path", sparse])
    models = sorted(sparse.glob("*/images.bin"), key=lambda p: p.stat().st_size, reverse=True)
    if not models:
        raise SystemExit(f"COLMAP mapper produced no model in {sparse}")
    best = models[0].parent          # largest model = most registered images
    if len(models) > 1:
        print(f"  [warn] {len(models)} sparse models, using the largest {best.name}")
    if not (dense / "sparse" / "images.txt").is_file():
        run([colmap, "image_undistorter", "--image_path", imgs, "--input_path", best,
             "--output_path", dense, "--output_type", "COLMAP"])
        run([colmap, "model_converter", "--input_path", dense / "sparse",
             "--output_path", dense / "sparse", "--output_type", "TXT"])
    return dense


# ------------------------------------------------------------ TXT model -----
def read_cameras_txt(path: Path) -> dict[int, np.ndarray]:
    Ks = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        cid, model, params = int(f[0]), f[1], list(map(float, f[4:]))
        if model == "PINHOLE":
            fx, fy, cx, cy = params
        elif model in ("SIMPLE_PINHOLE",):
            fx = fy = params[0]
            cx, cy = params[1:3]
        else:
            raise SystemExit(f"{path}: camera model {model} is not undistorted — run image_undistorter")
        Ks[cid] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return Ks


def qvec2rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images_txt(path: Path) -> dict[str, dict]:
    """name -> {E (world->cam 4x4), cam, pids (observed 3D point ids)}."""
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    out = {}
    for i in range(0, len(lines), 2):
        f = lines[i].split()
        q, t = np.array(list(map(float, f[1:5]))), np.array(list(map(float, f[5:8])))
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = qvec2rotmat(q), t
        obs = lines[i + 1].split() if i + 1 < len(lines) else []
        pids = np.array([int(p) for p in obs[2::3]], dtype=np.int64)
        out[f[9]] = {"E": E, "cam": int(f[8]), "pids": np.unique(pids[pids >= 0])}
    return out


def read_points_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ids, xyz = [], []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split(maxsplit=4)
        ids.append(int(f[0]))
        xyz.append([float(f[1]), float(f[2]), float(f[3])])
    return np.asarray(ids, dtype=np.int64), np.asarray(xyz, dtype=np.float64)


# ------------------------------------------------- MVSNet-style outputs -----
def depth_range(E: np.ndarray, X: np.ndarray) -> tuple[float, float]:
    """colmap2mvsnet.py: 1% / 99% depth of the view's sparse points, widened by 0.75 / 1.25."""
    z = np.sort((X @ E[:3, :3].T + E[:3, 3])[:, 2])
    z = z[z > 0]
    if len(z) < 10:
        return 0.0, 0.0
    return float(z[int(len(z) * .01)] * 0.75), float(z[int(len(z) * .99)] * 1.25)


def view_selection(centres: np.ndarray, obs: list[np.ndarray], pid2xyz: dict[int, np.ndarray],
                   theta0=5.0, sigma1=1.0, sigma2=10.0) -> np.ndarray:
    """MVSNet score(i, j) = sum over shared points of G(angle between the two viewing rays)."""
    n = len(centres)
    tracks: dict[int, list[int]] = {}
    for v, pids in enumerate(obs):
        for p in pids.tolist():
            tracks.setdefault(p, []).append(v)
    S = np.zeros((n, n))
    for p, vs in tracks.items():
        if len(vs) < 2:
            continue
        vs = np.asarray(vs)
        d = pid2xyz[p][None] - centres[vs]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        th = np.degrees(np.arccos(np.clip(d @ d.T, -1.0, 1.0)))
        g = np.where(th <= theta0, np.exp(-(th - theta0) ** 2 / (2 * sigma1 ** 2)),
                     np.exp(-(th - theta0) ** 2 / (2 * sigma2 ** 2)))
        np.fill_diagonal(g, 0.0)
        S[np.ix_(vs, vs)] += g
    return S


def write_cam(path: Path, E: np.ndarray, K: np.ndarray, dmin: float, dmax: float) -> None:
    rows = ["extrinsic"] + [" ".join(f"{v:.10f}" for v in r) for r in E] + ["", "intrinsic"] + \
           [" ".join(f"{v:.10f}" for v in r) for r in K] + ["", f"{dmin:.6f} {dmax:.6f}"]
    path.write_text("\n".join(rows) + "\n")


def write_log(path: Path, poses: list[np.ndarray | None]) -> None:
    with open(path, "w") as f:
        for k, P in enumerate(poses):
            f.write(f"{k} {k if P is not None else -1} 0\n")
            P = np.eye(4) if P is None else P
            f.write("\n".join(" ".join(f"{v:.12f}" for v in r) for r in P) + "\n")


def convert(raw: Path, dense: Path, dst: Path, npair: int) -> dict:
    names = raw_images(raw)
    sp = dense / "sparse"
    Ks = read_cameras_txt(sp / "cameras.txt")
    ims = read_images_txt(sp / "images.txt")
    pid, xyz = read_points_txt(sp / "points3D.txt")
    pid2xyz = dict(zip(pid.tolist(), xyz))
    pid_index = {p: i for i, p in enumerate(pid.tolist())}

    reg = [k for k, n in enumerate(names) if n in ims]          # raw index of registered views
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "cams_1").mkdir(exist_ok=True)
    centres, obs, keep = [], [], []
    for k in reg:
        im = ims[names[k]]
        X = xyz[[pid_index[p] for p in im["pids"].tolist() if p in pid_index]]
        dmin, dmax = depth_range(im["E"], X) if len(X) else (0.0, 0.0)
        if not dmax > dmin > 0:
            print(f"  [warn] {names[k]}: too few sparse points for a depth range, dropped")
            continue
        src = dense / "images" / names[k]
        out_img = dst / "images" / f"{k:08d}.jpg"
        if not out_img.is_file():
            if src.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copyfile(src, out_img)
            else:
                from PIL import Image
                Image.open(src).convert("RGB").save(out_img, quality=95)
        write_cam(dst / "cams_1" / f"{k:08d}_cam.txt", im["E"], Ks[im["cam"]], dmin, dmax)
        R, t = im["E"][:3, :3], im["E"][:3, 3]
        centres.append(-R.T @ t)
        obs.append(im["pids"])
        keep.append(k)

    S = view_selection(np.asarray(centres), obs, pid2xyz)
    lines = [str(len(keep))]
    for i, k in enumerate(keep):
        order = [j for j in np.argsort(-S[i]) if S[i, j] > 0][:npair]
        lines += [str(k), " ".join([str(len(order))] + [f"{keep[j]} {S[i, j]:.4f}" for j in order])]
    (dst / "pair.txt").write_text("\n".join(lines) + "\n")

    poses: list[np.ndarray | None] = [None] * len(names)
    for k in reg:                                               # all registered, even if dropped above
        poses[k] = np.linalg.inv(ims[names[k]]["E"])
    write_log(dst / f"{dst.name}.log", poses)
    return {"raw": len(names), "registered": len(reg), "views": len(keep)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, help="dir with one <Scene>/ of raw training images per scene")
    p.add_argument("--out", required=True, help="T&T root; writes <out>/training/<Scene>")
    p.add_argument("--work", required=True, help="COLMAP workspace root (<work>/<Scene>)")
    p.add_argument("--scenes", nargs="*", default=None, help=f"default: those of {TRAIN_SCENES} under --raw")
    p.add_argument("--colmap", default="colmap")
    p.add_argument("--no-gpu", action="store_true", help="SIFT on CPU (COLMAP built without CUDA)")
    p.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive",
                   help="exhaustive = official toolbox recipe")
    p.add_argument("--overlap", type=int, default=20, help="sequential matcher overlap")
    p.add_argument("--npair", type=int, default=10)
    args = p.parse_args(argv)

    raw_root, out_root, work_root = Path(args.raw), Path(args.out), Path(args.work)
    scenes = args.scenes or [s for s in TRAIN_SCENES if (raw_root / s).is_dir()]
    if not scenes:
        raise SystemExit(f"no training scene under {raw_root}")
    for s in scenes:
        print(f"=== {s} ===", flush=True)
        dense = colmap_sfm(args, raw_root / s, work_root / s)
        st = convert(raw_root / s, dense, out_root / "training" / s, args.npair)
        print(f"  {s}: {st['registered']}/{st['raw']} registered, {st['views']} views "
              f"-> {out_root / 'training' / s}", flush=True)


if __name__ == "__main__":
    main()
