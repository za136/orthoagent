# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "google-gnm[predict] @ git+https://github.com/google/GNM@69a73d4e70c0daacdb2af9e71cc8e52260868781",
#   "orthoagent",
#   "pillow>=11.3",
#   "pillow-heif>=0.21",
# ]
# [tool.uv.sources]
# orthoagent = { path = "../..", editable = true }
# ///
"""T-080: a photo or video of a face -> a 3D head, with Google's GNM (Apache 2.0), on your laptop.

    uv run scripts/face/photo_to_head.py data/face/side.jpg [data/face/front.jpg ...]
    uv run scripts/face/photo_to_head.py data/face/turning.mp4   # turn your head, front to side

A video gives its best front frame and its best side frame, saved as <name>_front.png and
<name>_side.png; from there on they are photos. For each photo the output folder gets:
    <name>.npz    for `uv run orthoagent face <name>.npz` (data/head_file.py describes it)
    <name>.html   the head in 3D: open it in a browser and turn it
    <name>.obj    the same head for Blender, MeshLab, ...

Nothing is uploaded: the photo stays on this computer. The first run downloads two models (3.5
GB, into ~/.cache/gnm). No GPU needed; about 6 GB of free memory; on a 2-core laptop 6 seconds
per front photo and 20 per side photo.
uv builds the environment from the lines above, so our own dependencies do not change.

Google's model card rules out medical diagnosis and identifying people: this is for research.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

from orthoagent.data.head_file import save_head
from orthoagent.tools.face import GNM_HEAD, GNM_LANDMARKS, profile, view_yaw

SOURCE = "google-gnm 3.0.0: gmr vit_large, photo + mirror image; glr vit_large on side photos"
HERE = Path(__file__).resolve().parent
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
VIEWS = {"front": (0.0, 18.0), "side": (90.0, 15.0)}  # (turn of the head, how far off is fine)
PARTS = {"lips": 1, "scleras": 2, "irises": 3, "pupils": 4}  # tints in viewer.html; 0 = skin


def _google(threads: int) -> tuple[dict, dict]:
    """The arguments every GNM model takes, and the two landmark models by size."""
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors.backends import tflite
    from gnm.shape import gnm_numpy

    which = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    how = dict(backend_options=tflite.TFLiteOptions(num_threads=threads))
    return which | how, dict(
        small=catalog.LandmarkModelPreset.EDGE_XXS, large=catalog.LandmarkModelPreset.VIT_LARGE
    )


def _face_finder(threads: int):
    from gnm.prediction.predictors import landmarks
    from gnm.prediction.predictors.detectors import iterative_detector

    args, size = _google(threads)
    small = landmarks.LandmarkModel.from_remote(**args, preset=size["small"])
    return iterative_detector.IterativeDetector(model=small)


class HeadModel:
    """Photo -> 3D head: Google's face finder, its regression model (GMR) and the head itself."""

    def __init__(self, threads: int = 4) -> None:
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import gmr
        from gnm.shape import gnm_numpy

        args, _ = _google(threads)
        self.detector = _face_finder(threads)
        self.regressor = gmr.GMRModel.from_remote(
            **args,
            preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image",
        )
        self.head = gnm_numpy.GNM.from_remote(version=args["version"], variant=args["variant"])
        self.mirror = np.asarray(self.head.mirror_indices)
        self.pairs = upper_face_pairs(np.asarray(self.head.template_vertex_positions), self.mirror)

    def close(self) -> None:
        """Give the 5 GB of the regression model back; `head` and `pairs` stay."""
        self.regressor.backend.close()
        del self.regressor

    def readings(self, rgb: np.ndarray) -> list[dict] | None:
        """RGB uint8 (H, W, 3) -> the head read from the photo and the head read from its mirror
        image, both the right way round; None if one of them shows no face."""
        photo, other = self._read(rgb), self._read(rgb[:, ::-1].copy())
        if photo is None or other is None:
            return None
        back = {
            "vertices_mm": other["vertices_mm"][self.mirror] * [-1, 1, 1],
            "vertices_px": other["vertices_px"][self.mirror] * [-1, 1] + [rgb.shape[1], 0],
            "yaw_deg": -other["yaw_deg"],
        }
        return [photo, back]

    def turn(self, rgb: np.ndarray) -> float | None:
        """How far the head is turned from the camera, from one reading; None without a face."""
        head = self._read(rgb)
        return None if head is None else head["yaw_deg"]

    def __call__(self, rgb: np.ndarray) -> dict | None:
        """The average of both readings: the head at rest (mm), on the photo (px) and its turn."""
        both = self.readings(rgb)
        return None if both is None else average(both)

    def _read(self, rgb: np.ndarray) -> dict | None:
        from gnm.prediction.predictors.core import camera

        boxes = self.detector.predict_from_image(rgb)
        if not len(boxes):
            return None
        roi = self.regressor.roi_from_box(boxes[0])
        h, w = rgb.shape[:2]
        lens = camera.PinholeIntrinsics.from_image_sizes([(w, h)])
        p = self.regressor.predict_from_rois([rgb], [roi], camera_to_image=lens.crop([roi]))
        shape = dict(identity=p.identity[0], expression=p.expression[0])
        still = dict(rotations=np.zeros((4, 3), np.float32), translation=np.zeros(3, np.float32))
        pose = dict(rotations=p.rotations[0], translation=p.translation[0])
        seen = np.asarray(self.head(**shape, **pose))  # metres, in front of the camera
        px = seen @ np.asarray(lens.camera_to_image[0]).T
        return {
            "vertices_mm": np.asarray(self.head(**shape, **still)) * 1000.0,
            "vertices_px": px[:, :2] / px[:, 2:],
            "yaw_deg": view_yaw(seen * 1000.0, GNM_HEAD, self.pairs),
        }


class LandmarkMarker:
    """Photo -> 729 points marked on it: Google's landmark model (GLR), loaded on first use."""

    def __init__(self, threads: int = 4) -> None:
        self.threads, self.model = threads, None

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vertex ids, their places in pixels, and how unsure the model is of each, in pixels.
        The photo must show a face."""
        if self.model is None:
            from gnm.prediction.predictors import landmarks

            args, size = _google(self.threads)
            self.detector = _face_finder(self.threads)
            self.model = landmarks.LandmarkModel.from_remote(**args, preset=size["large"])
        roi = self.model.roi_from_box(self.detector.predict_from_image(rgb)[0])
        p = self.model.predict_from_rois([rgb], [roi], refinement_steps=1)
        ids = np.asarray(self.model.decoder.metadata.landmark_indices)
        return ids, p.image_coordinates[0], p.image_sigmas[0].reshape(-1)


def average(readings: list[dict]) -> dict:
    turn = sum(np.exp(1j * np.radians(r["yaw_deg"])) for r in readings)
    return {
        "vertices_mm": np.mean([r["vertices_mm"] for r in readings], axis=0),
        "vertices_px": np.mean([r["vertices_px"] for r in readings], axis=0),
        "yaw_deg": float(np.degrees(np.angle(turn))),
    }


def marks_for(rgb: np.ndarray, yaw_deg: float, marker: Callable) -> dict:
    """The midline points that tools/face.py uses, marked on a side photo. Empty for a front
    photo: there the 3D head did as well without them (T-080)."""
    ids, px, sigmas = [], np.zeros((0, 2)), np.zeros(0)
    if abs(yaw_deg) >= 45.0:
        ids, px, sigmas = marker(rgb)
    at = {int(i): k for k, i in enumerate(ids)}
    keep = [i for i in (*GNM_LANDMARKS.upper, *GNM_LANDMARKS.lower) if i in at]
    rows = [at[i] for i in keep]
    return {
        "landmark_ids": np.array(keep, dtype=int),
        "landmarks_px": px[rows],
        "landmark_sigmas_px": sigmas[rows],
    }


def upper_face_pairs(template_m: np.ndarray, mirror: np.ndarray) -> np.ndarray:
    """(left, right) vertices between the mouth and the forehead, without the ears and the jaw."""
    x, y, z = (template_m * 1000.0).T
    left = np.flatnonzero((y > 268) & (y < 355) & (z > 85) & (x > 6))
    return np.column_stack([left, mirror[left]])


def pick_views(turns: list[float | None]) -> dict[str, int]:
    """Which frames of a video come closest to a front and to a side view, if any is near enough
    to a view we tested (turns in degrees; None or NaN = no face in that frame)."""
    kept = {}
    for view, (want, tolerance) in VIEWS.items():
        off = [abs(abs(t) - want) if t is not None and t == t else np.inf for t in turns]
        if off and min(off) <= tolerance:
            kept[view] = int(np.argmin(off))
    return kept


def read_video(path: Path, count: int) -> list[np.ndarray]:
    """`count` RGB frames, evenly spread over the video, the right way up."""
    import cv2

    video = cv2.VideoCapture(str(path))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.unique(np.linspace(0, max(total - 1, 0), count).astype(int)):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = video.read()
        if ok:
            frames.append(bgr[:, :, ::-1].copy())
    video.release()
    return frames


def frames_to_photos(path: Path, model: HeadModel, out: Path, count: int) -> list[Path]:
    """The best front and side frame of a video, saved as PNG files."""
    from PIL import Image

    frames = read_video(path, count)
    turns = [model.turn(f) for f in frames]
    photos = []
    for view, i in pick_views(turns).items():
        photos.append(out / f"{path.stem}_{view}.png")
        Image.fromarray(frames[i]).save(photos[-1])
        print(f"{path}: {view} view = frame {i + 1} of {len(frames)} read, {turns[i]:.0f} deg")
    return photos


def read_photo(path: Path, out: Path) -> tuple[Path, np.ndarray, str]:
    """The photo as RGB, the right way up, and the hash of its bytes. `orthoagent face` opens only
    JPG and PNG to draw on, so any other photo (iPhone: HEIC) is replaced by a PNG copy in `out`."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        common = im.format in ("JPEG", "PNG")
    if not common:
        path = out / f"{path.stem}.png"
        Image.fromarray(rgb).save(path)
    return path, rgb, hashlib.sha256(path.read_bytes()).hexdigest()


def write_obj(path: Path, v: np.ndarray, triangles: np.ndarray) -> None:
    lines = [f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in v]
    lines += [f"f {a} {b} {c}" for a, b, c in triangles + 1]
    path.write_text("\n".join(lines) + "\n")


def write_viewer(path: Path, model: HeadModel, v: np.ndarray, yaw: float) -> None:
    """viewer.html with the head inside: one file, no network."""
    g = model.head
    shown = np.asarray(g.triangles_group("~eye_exteriors"))  # the clear outer eye hides the iris
    part = np.zeros(len(v), np.uint8)
    for name, tint in PARTS.items():
        names = ("upper_lip", "lower_lip") if name == "lips" else (name,)
        for group in names:
            part[np.asarray(g.vertex_group_mask(group))] = tint
    p = profile(v, GNM_HEAD, model.pairs)
    lines = []
    if p["status"] == "OK":
        at = {k: v[i].round(2).tolist() for k, i in p["vertices"].items()}
        lines = [
            {"points": [at["nasion"], at["nose_base"], at["chin"]], "color": [0.09, 0.53, 0.66]},
            {"points": [at["nose_tip"], at["chin"]], "color": [0.76, 0.34, 0.16]},
        ]

    def b64(a: np.ndarray) -> str:
        return base64.b64encode(a.tobytes()).decode()

    data = {
        "xyz": b64(np.round(v * 50).astype("<i2")),
        "tri": b64(shown.astype("<u2")),
        "part": b64(part),
        "centre": ((v.min(0) + v.max(0)) / 2).round(1).tolist(),
        "yaw": round(float(np.clip(yaw, -90, 90)), 1),
        "lines": lines,
    }
    page = (HERE / "viewer.html").read_text()
    path.write_text(page.replace("/*DATA*/null", json.dumps(data), 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photos", nargs="+", type=Path, help="photos (JPG, PNG, HEIC) or videos")
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "data" / "face")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--frames", type=int, default=16, help="how many frames of a video to read")
    a = ap.parse_args()
    missing = [str(p) for p in a.photos if not p.is_file()]
    if missing:
        ap.error(f"no such file: {', '.join(missing)}")
    names = [p.stem for p in a.photos]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        ap.error(f"files with the same name would overwrite each other's results: {twice}")
    import pillow_heif

    pillow_heif.register_heif_opener()  # iPhone photos
    model = HeadModel(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    failed, photos, heads = 0, [], []
    for path in a.photos:
        if path.suffix.lower() not in VIDEO:
            photos.append(path)
            continue
        kept = frames_to_photos(path, model, a.out, a.frames)
        if not kept:
            print(f"{path}: NO_VIEW, no front or side view of a face found")
            failed += 1
        photos += kept
    for given in photos:
        path, rgb, sha = read_photo(given, a.out)
        head = model(rgb)
        if head is None:
            print(f"{path}: NO_FACE, no face found")
            failed += 1
            continue
        to = a.out / path.stem
        write_viewer(to.with_suffix(".html"), model, head["vertices_mm"], head["yaw_deg"])
        write_obj(to.with_suffix(".obj"), head["vertices_mm"], np.asarray(model.head.triangles))
        heads.append((path, to, rgb, head, dict(photo_sha256=sha, photo_wh=rgb.shape[1::-1])))
    model.close()  # both big models at once would need 9 GB
    marker = LandmarkMarker(a.threads)
    for path, to, rgb, head, photo in heads:
        marks = marks_for(rgb, head["yaw_deg"], marker)
        file = to.with_suffix(".npz")
        save_head(file, pairs=model.pairs, source=SOURCE, **head, **marks, **photo)
        print(f"{path}: turned {head['yaw_deg']:.0f} deg from the camera -> {file} (.html .obj)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
