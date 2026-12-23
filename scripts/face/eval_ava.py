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
"""T-080: Google's face models on photos, against real 3D scans of the same 256 people.

    uv run scripts/face/eval_ava.py fetch     170 MB: one calm moment per person, the front and
                                              the side camera, the scan. No whole archives
    uv run scripts/face/eval_ava.py predict   about 2 h on a 2-core laptop, 10 GB of memory;
                                              stop and restart freely
    uv run scripts/face/eval_ava.py report    the tables of docs/experiments/T-080.md, and
                                              --reference FILE for configs/calibration/

Compared per view: the 3D head from the photo ("photo"), the average with the head from its
mirror image ("mean"), and on side photos the points marked on the photo ("marked"). "usable" is
what the tool reports: without photos that cut off the profile and without hidden chins.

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
from orthoagent.data.head_file import OK, HeadRead
from orthoagent.tools.face import GNM_HEAD, Topology, measure_profile, profile
from orthoagent.tools.face_tools import read_view

BUCKET = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB"
IDS = "https://raw.githubusercontent.com/facebookresearch/ava-256/main/256_ids.csv"
VIEWS = {"front": 0, "side": 90}  # the camera nearest to so many degrees, at eye level
YAW = {"front": [0, 18], "side": [75, 112]}  # the turns the model read on these photos
READ_FROM = {"front": "head", "side": "photo"}  # what the tool measures on (T-080)
MAX_CHIN_SIGMA = 0.012  # of the face height. 8 of 226 whole profiles are above 0.013, all of them
# full beards; everyone else is below 0.0115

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


def numbers(p: dict) -> dict:
    """The measurements of a profile, or why there are none."""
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


def view_row(readings: list[dict], marks: dict, pairs: np.ndarray, photo_wh: tuple) -> dict:
    """One photo: the two 3D heads, their average, and what the tool itself would read."""
    from photo_to_head import average

    heads = {"photo": readings[0], "mirrored": readings[1], "mean": average(readings)}
    row = {"status": "OK", "yaw_deg": heads["mean"]["yaw_deg"]}
    for name, h in heads.items():
        row[name] = numbers(profile(h["vertices_mm"], GNM_HEAD, pairs))
    whole = HeadRead(OK, pairs=pairs, photo_wh=photo_wh, **heads["mean"], **marks)
    for name, source in (("tool_head", "head"), ("marked", "photo")):
        if source == "photo" and not len(marks["landmark_ids"]):
            continue
        r = read_view(whole, source)
        signs = {"cut_off": list(r.cut_off), "chin_sigma_ratio": r.chin_sigma_ratio}
        row[name] = numbers(r.profile) | signs
    return row


def usable(row: dict, view: str) -> dict | None:
    """The numbers the tool would report for this person's photo; None if it would refuse it."""
    m = row.get(view, {}).get("marked" if READ_FROM[view] == "photo" else "tool_head", {})
    if m.get("status") != "OK" or m["cut_off"] or (m["chin_sigma_ratio"] or 0) > MAX_CHIN_SIGMA:
        return None
    return m


def predict(ava: Ava, a: argparse.Namespace) -> None:
    """measured.json: capture -> the scan's numbers and the models', per view and reading."""
    from photo_to_head import HeadModel, LandmarkMarker, average, marks_for

    manifest, path = _load(ava.root / "manifest.json"), ava.root / "measured.json"
    done = _load(path)
    pairs = scan_pairs(np.mean([ava.mean_scan(c) for c in manifest], axis=0))
    model, marker, t0 = None, LandmarkMarker(a.threads), time.perf_counter()
    for k, (cap, m) in enumerate(list(manifest.items())[: a.limit]):
        row = done.setdefault(cap, {})
        if "scan" not in row:
            row["scan"] = numbers(profile(ava.scan(cap, m["frame"]), AVA_HEAD, pairs))
        for view, camera in m["views"].items():
            if view in row:
                continue
            model = model or HeadModel(a.threads)
            rgb = ava.image(cap, camera, m["frame"])
            both = model.readings(rgb)
            if both is None:
                row[view] = {"status": "NO_FACE"}
                continue
            marks = marks_for(rgb, average(both)["yaw_deg"], marker)
            row[view] = view_row(both, marks, model.pairs, rgb.shape[1::-1])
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

    done = list(_load(ava.root / "measured.json").values())
    names = [k for k in done[0]["scan"] if k.endswith(("_deg", "_mm", "_ratio"))]
    names = [k for k in names if k not in ("mouth_gap_mm", "nose_angle_deg")]

    def column(name: str, pick) -> np.ndarray:
        rows = [pick(row) or {} for row in done]
        return np.array([np.nan if r.get(name) is None else r[name] for r in rows], dtype=float)

    def reading(view: str, name: str):
        if name == "usable":
            return lambda row: usable(row, view)
        return lambda row: row.get(view, {}).get(name)

    table: dict = {}
    for view in VIEWS:
        found = [row for row in done if row.get(view, {}).get("status") == "OK"]
        kept = sum(usable(row, view) is not None for row in found)
        print(f"\n{view} photo: a face in {len(found)} of {len(done)}, {kept} of them usable")
        print(f"{'':24}{'reading':10}{'r [95%]':>21}{'slope':>7}{'explained':>11}"
              f"{'error':>8}{'guessing':>10}")  # fmt: skip
        for name in names:
            for kind in ("photo", "mean", *(["marked"] if view == "side" else []), "usable"):
                truth, said = (
                    column(name, lambda row: row["scan"]),
                    column(name, reading(view, kind)),
                )
                if np.isfinite(said).sum() < 3:
                    continue  # a side view on which left and right cannot be told apart
                s = score(truth, said, np.random.default_rng(0), a.draws)
                table[f"{view}.{name}.{kind}"] = s
                d = 3 if name.endswith("_ratio") else 2
                ci = "{:.2f}, {:.2f}".format(*s["r_ci95"])
                print(f"{name if kind == 'photo' else '':24}{kind:10}{s['r']:6.2f} [{ci}]"
                      f"{s['slope']:7.2f}{s['explained'] * 100:10.0f}%{s['error']:8.{d}f}"
                      f"{s['error_of_guessing']:10.{d}f}")  # fmt: skip
        yaw = np.abs(column("yaw_deg", lambda row, view=view: row.get(view)))
        print(f"the model reads a turn of {np.nanmin(yaw):.0f} to {np.nanmax(yaw):.0f} deg")
    if a.json:
        atomic_write_text(Path(a.json), json.dumps(table, indent=1) + "\n")
    if a.reference:
        gaps = np.concatenate([column("mouth_gap_mm", reading(v, "mean")) for v in VIEWS])
        views = {}
        for view in VIEWS:
            rows = {}
            for name in names:
                if name in ("face_height_mm", "convexity_glabella_deg"):
                    continue  # not reported: a size and a second way to say the chin angle
                s = table.get(f"{view}.{name}.usable")
                if s is None:
                    continue
                steps = np.nanpercentile(
                    column(name, reading(view, "usable")), np.arange(0, 101, 5)
                )
                digits = 4 if name.endswith("_ratio") else 2
                rows[name] = {
                    "explained": round(s["explained"], 2),
                    "error": round(s["error"], digits),
                    "percentiles": [round(float(x), digits) for x in steps],
                }
            views[view] = {
                "yaw_deg": YAW[view],
                "read_from": READ_FROM[view],
                "people": sum(usable(row, view) is not None for row in done),
                "measurements": rows,
            }
        ref = {
            "source": SOURCE,
            "made_by": "scripts/face/eval_ava.py report --reference (T-080)",
            "data": "group statistics of the volunteers of Ava-256 (Martinez et al. 2024, "
            "github.com/facebookresearch/ava-256, CC BY-NC 4.0)",
            "min_explained": 0.5,
            "max_mouth_gap_mm": round(float(np.ceil(np.nanmax(gaps) * 2) / 2), 1),
            "max_chin_sigma_ratio": MAX_CHIN_SIGMA,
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
