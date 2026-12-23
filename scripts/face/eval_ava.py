# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "google-gnm[predict] @ git+https://github.com/google/GNM@69a73d4e70c0daacdb2af9e71cc8e52260868781",
#   "orthoagent",
#   "pillow>=11.3",
#   "requests>=2.32",
# ]
# [tool.uv.sources]
# orthoagent = { path = "../..", editable = true }
# ///
"""T-080: Google's photo -> 3D head model against real 3D scans of the same 256 people.

    uv run scripts/face/eval_ava.py fetch     170 MB: one calm moment per person, the front and
                                              the side camera, the scan. No whole archives
    uv run scripts/face/eval_ava.py predict   about 1 h on 4 CPU cores; stop and restart freely
    uv run scripts/face/eval_ava.py report    the tables of docs/experiments/T-080.md, and
                                              --reference FILE for configs/calibration/

Data: Ava-256 (Martinez et al. 2024, github.com/facebookresearch/ava-256, CC BY-NC 4.0). The
volunteers agreed to the capture and its distribution. Images, scans and per-person numbers stay
in data/ (never in git); only group statistics leave it.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from remote_zip import open_zip

from orthoagent.core.fsutil import atomic_write_text
from orthoagent.tools.face import GNM_HEAD, Topology, measure_profile, profile

BUCKET = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB"
IDS = "https://raw.githubusercontent.com/facebookresearch/ava-256/main/256_ids.csv"
VIEWS = {"front": 0, "side": 90}  # the camera nearest to so many degrees, at eye level
YAW = {"front": [0, 18], "side": [75, 112]}  # the turns the model read on these photos

# The scans' mesh (7,306 vertices): the same midline description as GNM_HEAD.
AVA_HEAD = Topology(
    name="ava-256",
    n_vertices=7306,
    upper=(
        *(5987, 3377, 3715, 3682, 3376, 5710, 5669, 5668, 3367, 3366, 5701, 3397, 3396, 5679),
        *(5681, 3340, 3568, 3567, 2997, 3357, 3573, 3572, 3380, 3576, 3349, 3358, 3350, 3964),
        *(3381, 3360, 5301, 5321, 3390, 3348, 3375, 3996, 3138, 5262, 4053, 3414, 3468),
    ),
    lower=(
        *(3383, 3362, 4033, 3382, 5367, 3352, 3139, 5313, 5506, 5505, 2991, 5726, 3392, 3391),
        *(5442, 5470, 5474, 3394, 3395, 5568, 6261, 6265, 3353, 3399, 6275, 3400, 3368, 3404),
        *(3371, 7033, 3342, 7062, 6762, 7117, 3407),
    ),
    glabella=5987,
    nasion=3682,
    nose_tip=2997,
    nose_base=3350,
    upper_lip=(3390, 5262),
    lower_lip=(3383, 3382),
    chin=(3391, 5568),
    throat=(6261, 7117),
    neck=3407,
)


class Ava:
    """The few files we need of each capture, kept under `root` once fetched."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _file(self, name: str, url: str) -> Path:
        p = self.root / name
        if not p.exists():
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(r.content)
        return p

    def _member(self, cap: str, archive: str, member: str) -> Path:
        p = self.root / "cap" / cap / "frames" / member
        if not p.exists():
            data = open_zip(f"{BUCKET}/{cap}/decoder/{archive}").read(member)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        return p

    def _own(self, cap: str, rel: str) -> Path:
        return self._file(f"cap/{cap}/{rel}", f"{BUCKET}/{cap}/decoder/{rel}")

    def captures(self) -> list[str]:
        rows = csv.DictReader(io.StringIO(self._file("256_ids.csv", IDS).read_text()))
        return [f"{r['mcd']}--{r['mct']}--{r['sid']}" for r in rows]

    def frames(self, cap: str, segment: str) -> list[int]:
        rows = csv.DictReader(io.StringIO(self._own(cap, "frame_list.csv").read_text()))
        return [int(r["frame_id"]) for r in rows if r["seg_id"] == segment]

    def scan(self, cap: str, frame: int) -> np.ndarray:
        zipped = "kinematic_tracking/registration_vertices.zip"
        return _ply_vertices(self._member(cap, zipped, f"{frame:06d}.ply").read_bytes())

    def mean_scan(self, cap: str) -> np.ndarray:
        return np.load(self._own(cap, "kinematic_tracking/registration_vertices_mean.npy")).reshape(
            -1, 3
        )

    def image(self, cap: str, camera: str, frame: int) -> np.ndarray:
        from PIL import Image

        member = f"cam{camera}/{frame:06d}.avif"
        with Image.open(self._member(cap, f"image/cam{camera}.zip", member)) as im:
            return np.asarray(im.convert("RGB"))

    def cameras_by_angle(self, cap: str, frame: int) -> dict[str, np.ndarray]:
        """camera id -> the direction from the head to it, in the head's own axes."""
        head = np.loadtxt(self._member(cap, "head_pose/head_pose.zip", f"{frame:06d}.txt"))
        out = {}
        for c in json.loads(self._own(cap, "camera_calibration.json").read_text())["KRT"]:
            rt = np.array(c["T"])[:4, :3].T
            to = head[:3, :3].T @ (-rt[:, :3].T @ rt[:, 3] - head[:3, 3])
            out[c["cameraId"]] = to / np.linalg.norm(to)
        return out


def _ply_vertices(raw: bytes) -> np.ndarray:
    header, body = raw.split(b"end_header\n", 1)
    text = header.decode()
    n = int(re.search(r"element vertex (\d+)", text)[1])
    if "format ascii" in text:
        return np.loadtxt(io.BytesIO(body), max_rows=n)[:, :3]
    kinds = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1"}
    props = re.findall(r"property (\w+) (\w+)", text.split("element face")[0])
    row = np.dtype([(f"{name}{i}", kinds[k]) for i, (k, name) in enumerate(props)])
    a = np.frombuffer(body, dtype=row, count=n)
    return np.column_stack([a[f] for f in row.names[:3]]).astype(float)


def scan_pairs(mean: np.ndarray) -> np.ndarray:
    """(left, right) partners on the upper face of the scans' mesh. It is not exactly mirrored,
    so a partner is the vertex nearest to the mirrored one, if within 1.5 mm."""
    x, y, z = mean.T
    left = np.flatnonzero((y > 0) & (y < 90) & (z > 5) & (x > 6))
    far = np.linalg.norm(mean[left][:, None] * [-1, 1, 1] - mean[None], axis=2)
    right = far.argmin(axis=1)
    near = far.min(axis=1) < 1.5
    return np.column_stack([left[near], right[near]])


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def fetch(ava: Ava, a: argparse.Namespace) -> None:
    """manifest.json: capture -> the middle frame of its neutral moment and a camera per view."""
    path = ava.root / "manifest.json"
    manifest = _load(path)

    def one(cap: str) -> dict:
        moments = ava.frames(cap, "EXP_neutral_peak")
        frame = moments[len(moments) // 2]
        ava.scan(cap, frame)
        ava.mean_scan(cap)
        towards = ava.cameras_by_angle(cap, frame)
        got = {"frame": frame, "views": {}}
        for view, deg in VIEWS.items():
            want = np.array([np.sin(np.radians(deg)), 0.0, np.cos(np.radians(deg))])
            for camera in sorted(towards, key=lambda c: -towards[c] @ want)[:3]:
                try:  # about 0.1% of the images are missing in the archive itself
                    ava.image(cap, camera, frame)
                except KeyError:
                    continue
                got["views"][view] = camera
                break
        return got

    todo = [c for c in ava.captures() if c not in manifest][: a.limit]
    with ThreadPoolExecutor(12) as pool:
        for cap, got in zip(todo, pool.map(one, todo), strict=True):
            manifest[cap] = got
    atomic_write_text(path, json.dumps(manifest))
    print(f"{len(manifest)} people ready in {ava.root}")


def measured(vertices: np.ndarray, topo: Topology, pairs: np.ndarray) -> dict:
    p = profile(vertices, topo, pairs)
    if p["status"] != "OK":
        return {"status": p["status"], "reason": p["reason"]}
    n, tip, chin = (p["points"][k] for k in ("nasion", "nose_tip", "chin"))
    a, b = tip - n, chin - tip
    nose = float(np.degrees(np.arctan2(a[1] * b[0] - a[0] * b[1], a @ b)))  # for eval_aariz.py
    return {
        "status": "OK",
        **measure_profile(p),
        "nose_angle_deg": nose,
        "mouth_gap_mm": p["mouth_gap_mm"],
    }


def predict(ava: Ava, a: argparse.Namespace) -> None:
    """measured.json: capture -> the scan's numbers and the model's, per view and per reading."""
    from photo_to_head import FaceModel, average

    manifest, path = _load(ava.root / "manifest.json"), ava.root / "measured.json"
    done = _load(path)
    pairs = scan_pairs(np.mean([ava.mean_scan(c) for c in manifest], axis=0))
    model, t0 = None, time.perf_counter()
    for k, (cap, m) in enumerate(list(manifest.items())[: a.limit]):
        row = done.setdefault(cap, {})
        if "scan" not in row:
            row["scan"] = measured(ava.scan(cap, m["frame"]), AVA_HEAD, pairs)
        for view, camera in m["views"].items():
            if view in row:
                continue
            model = model or FaceModel(a.threads)
            both = model.readings(ava.image(cap, camera, m["frame"]))
            if both is None:
                row[view] = {"status": "NO_FACE"}
                continue
            heads = {"photo": both[0], "mirrored": both[1], "mean": average(both)}
            row[view] = {
                "status": "OK",
                "yaw_deg": heads["mean"]["yaw_deg"],
                **{k: measured(h["vertices_mm"], GNM_HEAD, model.pairs) for k, h in heads.items()},
            }
            atomic_write_text(path, json.dumps(done))
            print(f"{k + 1}/{len(manifest)} {view} {time.perf_counter() - t0:.0f} s", flush=True)
    atomic_write_text(path, json.dumps(done))


def score(truth: np.ndarray, said: np.ndarray, rng: np.random.Generator, draws: int) -> dict:
    """How much of the differences between people the model reproduces. The straight line from
    its numbers to the scan's is fitted without the person it is tested on (leave-one-out)."""
    ok = np.isfinite(truth) & np.isfinite(said)
    t, p = truth[ok], said[ok]
    n = len(t)
    dp, dt = p - p.mean(), t - t.mean()
    fit = (dp @ dt) / (dp @ dp)
    left_out = (dt - fit * dp) / (1 - 1 / n - dp**2 / (dp @ dp))
    guess = dt * n / (n - 1)  # "everybody has the average face", also without the person
    picks = rng.integers(0, n, (draws, n))
    lo, hi = np.percentile([np.corrcoef(t[i], p[i])[0, 1] for i in picks], [2.5, 97.5])
    return {
        "n": n,
        "r": float(np.corrcoef(t, p)[0, 1]),
        "r_ci95": [float(lo), float(hi)],
        "slope": float((dp @ dt) / (dt @ dt)),
        "bias": float((p - t).mean()),
        "explained": float(1 - (left_out**2).sum() / (guess**2).sum()),
        "error": float(np.abs(left_out).mean()),
        "error_raw": float(np.abs(p - t).mean()),
        "error_of_guessing": float(np.abs(guess).mean()),
        "truth_mean": float(t.mean()),
        "truth_sd": float(t.std(ddof=1)),
    }


def report(ava: Ava, a: argparse.Namespace) -> None:
    from photo_to_head import SOURCE

    done = _load(ava.root / "measured.json")
    names = [k for k in next(iter(done.values()))["scan"] if k.endswith(("_deg", "_mm", "_ratio"))]
    names = [k for k in names if k not in ("mouth_gap_mm", "nose_angle_deg")]

    def column(name: str, *where: str) -> np.ndarray:
        out = []
        for row in done.values():
            for key in where:
                row = row.get(key, {})
            out.append(np.nan if row.get(name) is None else row[name])
        return np.array(out, dtype=float)

    table: dict = {}
    for view in VIEWS:
        found = sum(row.get(view, {}).get("status") == "OK" for row in done.values())
        print(f"\n{view} photo: {found} of {len(done)} people")
        print(f"{'':24}{'reading':10}{'r [95%]':>21}{'slope':>7}{'explained':>11}"
              f"{'error':>8}{'guessing':>10}")  # fmt: skip
        for name in names:
            for reading in ("photo", "mean"):
                rng = np.random.default_rng(0)
                s = score(column(name, "scan"), column(name, view, reading), rng, a.draws)
                table[f"{view}.{name}.{reading}"] = s
                d = 3 if name.endswith("_ratio") else 2
                ci = "{:.2f}, {:.2f}".format(*s["r_ci95"])
                print(f"{name if reading == 'photo' else '':24}{reading:10}{s['r']:6.2f} [{ci}]"
                      f"{s['slope']:7.2f}{s['explained'] * 100:10.0f}%{s['error']:8.{d}f}"
                      f"{s['error_of_guessing']:10.{d}f}")  # fmt: skip
        yaw = np.abs(column("yaw_deg", view))
        print(f"the model reads a turn of {np.nanmin(yaw):.0f} to {np.nanmax(yaw):.0f} deg")
    if a.json:
        atomic_write_text(Path(a.json), json.dumps(table, indent=1) + "\n")
    if a.reference:
        gaps = np.concatenate([column("mouth_gap_mm", v, "mean") for v in VIEWS])
        views = {}
        for view in VIEWS:
            rows = {}
            for name in names:
                if name in ("face_height_mm", "convexity_glabella_deg"):
                    continue  # not reported: a size and a second way to say the chin angle
                s, said = table[f"{view}.{name}.mean"], column(name, view, "mean")
                steps = np.nanpercentile(said, np.arange(0, 101, 5))
                digits = 4 if name.endswith("_ratio") else 2
                rows[name] = {
                    "explained": round(s["explained"], 2),
                    "error": round(s["error"], digits),
                    "percentiles": [round(float(x), digits) for x in steps],
                }
            views[view] = {"yaw_deg": YAW[view], "measurements": rows}
        ref = {
            "source": SOURCE,
            "made_by": "scripts/face/eval_ava.py report --reference (T-080)",
            "data": "group statistics of 256 volunteers of Ava-256 (Martinez et al. 2024, "
            "github.com/facebookresearch/ava-256, CC BY-NC 4.0)",
            "min_explained": 0.5,
            "max_mouth_gap_mm": round(float(np.ceil(np.nanmax(gaps) * 2) / 2), 1),
            "views": views,
        }
        atomic_write_text(Path(a.reference), json.dumps(ref, indent=1) + "\n")
        print(f"\nreference table -> {a.reference}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["fetch", "predict", "report"])
    home = Path(__file__).resolve().parents[2] / "data" / "face" / "ava256"
    ap.add_argument("--data", type=Path, default=home)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only so many people (to try it out)")
    ap.add_argument("--draws", type=int, default=2000, help="report: bootstrap draws")
    ap.add_argument("--json", default=None, help="report: write the group statistics here")
    ap.add_argument("--reference", default=None, help="report: write the reference table here")
    a = ap.parse_args()
    {"fetch": fetch, "predict": predict, "report": report}[a.step](Ava(a.data), a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
