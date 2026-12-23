"""Read one radiograph file for `orthoagent analyze` (T-060): PNG/JPG like the caches, DICOM safely.

    file ─┬─ PNG / JPG / other Pillow formats ─► grey, 8-bit levels: as the FracAtlas / GRAZ caches
          └─ DICOM ("DICM" magic or .dcm) ─► modality LUT ─► VOI (window or LUT) or p1–p99
                                           ─► MONOCHROME1 inverted ─► 8-bit levels
    ─► ImageRead: float32 (H, W) in [0, 1], bone bright, original pixels; or an explicit status

Rule 5 (never guess): anything we cannot read faithfully gets a status, never pixels.

    OK                              pixels are in `image`
    UNREADABLE                      not an image file, or broken (truncated, empty, missing)
    UNSUPPORTED_IMAGE               readable, but not one 2D grey radiograph with square pixels
    UNSUPPORTED_DICOM_COMPRESSION   compressed DICOM that no installed decoder can read
    DICOM_READER_MISSING            a DICOM, but pydicom is not installed (`--extra dicom`)
    BLANK_IMAGE                     no contrast at all

Millimetres: `spacing_status` says how far a pixel size can be trusted (D-040). An X-ray
magnifies the anatomy by 5-15% at the detector, so only a calibrated spacing is anatomy-true.

    CALIBRATED_MM        PixelSpacing with a calibration type (GEOMETRY or FIDUCIAL)
    APPROX_DETECTOR_MM   ImagerPixelSpacing (detector plane), or PixelSpacing of unknown kind
    UNCALIBRATED         no spacing (every PNG/JPG): pixels only

Privacy: from a DICOM only pixels and the technical tags above are read. Patient tags never
reach the result, and the case id is a hash of the bytes (FileCaseStore), not the file name.

Pure numpy at import; Pillow and pydicom are imported when a file needs them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OK = "OK"
UNREADABLE = "UNREADABLE"
UNSUPPORTED_IMAGE = "UNSUPPORTED_IMAGE"
UNSUPPORTED_DICOM_COMPRESSION = "UNSUPPORTED_DICOM_COMPRESSION"
DICOM_READER_MISSING = "DICOM_READER_MISSING"
BLANK_IMAGE = "BLANK_IMAGE"

CALIBRATED_MM = "CALIBRATED_MM"
APPROX_DETECTOR_MM = "APPROX_DETECTOR_MM"
UNCALIBRATED = "UNCALIBRATED"

_DICOM_SUFFIXES = {".dcm", ".dicom"}
_SIXTEEN_BIT = {"I;16", "I;16B", "I;16L", "I;16N", "I"}


@dataclass(frozen=True)
class ImageRead:
    status: str
    image: np.ndarray | None = None  # float32 (H, W) in [0, 1] at 8-bit levels; bone bright
    format: str | None = None  # "png", "jpeg", "dicom", ...
    spacing_mm: tuple[float, float] | None = None  # (row, column) mm per pixel
    spacing_status: str = UNCALIBRATED
    notes: tuple[str, ...] = ()  # what was done to the pixels, in order
    detail: str | None = None  # why, when the status is not OK
    sha256: str | None = None  # of the file's bytes

    def info(self) -> dict:
        """JSON-safe summary, no pixels."""
        if self.status != OK:
            return {"status": self.status, "format": self.format, "detail": self.detail}
        return {
            "status": OK,
            "format": self.format,
            "size_hw": list(self.image.shape),
            "spacing_mm": list(self.spacing_mm) if self.spacing_mm else None,
            "spacing_status": self.spacing_status,
            "notes": list(self.notes),
        }


def read_image(path: str | Path) -> ImageRead:
    """Never raises for a bad file: every failure is a status with a detail."""
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as e:
        return ImageRead(UNREADABLE, detail=f"cannot read the file: {e.strerror or e}")
    sha = hashlib.sha256(raw).hexdigest()
    if raw[128:132] == b"DICM" or p.suffix.lower() in _DICOM_SUFFIXES:
        r = _read_dicom(raw)
    else:
        r = _read_pillow(raw)
    return dataclasses.replace(r, sha256=sha)


def _finish(y: np.ndarray, fmt: str, notes: list[str], **spacing) -> ImageRead:
    """[0, 1] floats -> 8-bit levels (what every model was trained on), or BLANK_IMAGE."""
    u8 = y if y.dtype == np.uint8 else np.round(np.clip(y, 0.0, 1.0) * 255).astype(np.uint8)
    if u8.max() == u8.min():
        return ImageRead(BLANK_IMAGE, format=fmt, detail="the image has no contrast")
    return ImageRead(OK, u8.astype(np.float32) / 255.0, fmt, notes=tuple(notes), **spacing)


# ── PNG / JPG (Pillow) ────────────────────────────────────────────────────────────────────


def _read_pillow(raw: bytes) -> ImageRead:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(raw)) as im:
            fmt = (im.format or "image").lower()
            if getattr(im, "n_frames", 1) > 1:
                return ImageRead(UNSUPPORTED_IMAGE, format=fmt, detail="a multi-frame image")
            im.load()  # decode now: a truncated file fails here
            if im.mode == "F":
                return ImageRead(UNSUPPORTED_IMAGE, format=fmt, detail="a floating-point image")
            if im.mode in _SIXTEEN_BIT:
                return _sixteen_bit(np.asarray(im), fmt)
            return _finish(np.asarray(im.convert("L")), fmt, [])  # the FracAtlas cache's grey
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as e:
        return ImageRead(UNREADABLE, detail=f"not a readable image: {e}")


def _sixteen_bit(arr: np.ndarray, fmt: str) -> ImageRead:
    """The image's own window, as the GRAZPEDWRI-DX cache (grazpedwri.to_uint8): its top 8 bits.
    'Top' of the depth it uses, so 12-bit data in a 16-bit file is not crushed to black; a
    full-range file (GRAZ) shifts by 8 and matches its cache exactly."""
    arr = arr.astype(np.int64)
    if arr.min() < 0 or arr.max() > 65535:
        return ImageRead(UNSUPPORTED_IMAGE, format=fmt, detail="pixel values outside 0-65535")
    shift = max(int(arr.max()).bit_length() - 8, 0)
    note = f"16-bit: top 8 of the {shift + 8} bits used (>> {shift})"
    return _finish((arr >> shift).astype(np.uint8), fmt, [note])


# ── DICOM (pydicom) ───────────────────────────────────────────────────────────────────────


def _read_dicom(raw: bytes) -> ImageRead:
    try:
        import pydicom
    except ImportError:
        return ImageRead(
            DICOM_READER_MISSING,
            format="dicom",
            detail="pydicom is not installed: uv sync --extra dicom (or pip install pydicom)",
        )
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        if "PixelData" not in ds:
            return ImageRead(UNREADABLE, format="dicom", detail="the DICOM holds no pixel data")
        frames = int(ds.get("NumberOfFrames", 1) or 1)
        photometric = str(ds.get("PhotometricInterpretation", "")).strip()
        samples = int(ds.get("SamplesPerPixel", 1) or 1)
    except Exception as e:  # pydicom raises many kinds on a broken file
        return ImageRead(UNREADABLE, format="dicom", detail=f"not a readable DICOM: {e}")

    def refuse(why: str) -> ImageRead:
        return ImageRead(UNSUPPORTED_IMAGE, format="dicom", detail=why)

    if frames > 1:
        return refuse(f"a multi-frame DICOM ({frames} frames)")
    if samples != 1 or photometric not in ("MONOCHROME1", "MONOCHROME2"):
        return refuse(f"not a grey radiograph (PhotometricInterpretation {photometric or '?'})")
    spacing, spacing_status, spacing_note = _spacing(ds)
    aspect = ds.get("PixelAspectRatio")
    if (spacing and abs(spacing[0] - spacing[1]) > 0.01 * max(spacing)) or (
        aspect and len(aspect) == 2 and int(aspect[0]) != int(aspect[1])
    ):
        return refuse("non-square pixels: angles measured in pixels would be distorted")

    syntax = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    try:
        arr = ds.pixel_array
    except Exception as e:
        if syntax is not None and syntax.is_compressed:
            return ImageRead(
                UNSUPPORTED_DICOM_COMPRESSION,
                format="dicom",
                detail=f"{syntax.name}: no installed decoder reads it ({str(e).splitlines()[0]})",
            )
        return ImageRead(UNREADABLE, format="dicom", detail=f"cannot decode the pixels: {e}")

    notes: list[str] = []
    x = _modality(arr, ds, notes)
    y = _voi(x, ds, notes)
    if y is None:
        return ImageRead(BLANK_IMAGE, format="dicom", detail="the image has no contrast")
    if photometric == "MONOCHROME1":
        y = 1.0 - y
        notes.append("MONOCHROME1 inverted: bone bright")
    if spacing_note:
        notes.append(spacing_note)
    return _finish(y, "dicom", notes, spacing_mm=spacing, spacing_status=spacing_status)


def _spacing(ds) -> tuple[tuple[float, float] | None, str, str | None]:
    def pair(v) -> tuple[float, float]:
        return float(v[0]), float(v[1])

    pixel, imager = ds.get("PixelSpacing"), ds.get("ImagerPixelSpacing")
    kind = str(ds.get("PixelSpacingCalibrationType", "") or "").strip().upper()
    if pixel and kind in ("GEOMETRY", "FIDUCIAL"):
        return pair(pixel), CALIBRATED_MM, f"PixelSpacing calibrated ({kind})"
    if pixel:
        return pair(pixel), APPROX_DETECTOR_MM, "PixelSpacing of unknown calibration: approximate"
    if imager:
        return pair(imager), APPROX_DETECTOR_MM, "ImagerPixelSpacing: detector plane, magnified"
    return None, UNCALIBRATED, None


def _first(v) -> float:
    """WindowCenter/Width may hold several windows; the first is the default."""
    try:
        return float(v)
    except TypeError:
        return float(v[0])


def _modality(arr: np.ndarray, ds, notes: list[str]) -> np.ndarray:
    """Stored values -> modality values (PS3.3 C.11.1): a modality LUT or slope/intercept."""
    if "ModalityLUTSequence" in ds:
        from pydicom.pixels import apply_modality_lut

        notes.append("modality LUT")
        return np.asarray(apply_modality_lut(arr, ds), np.float64)
    slope = float(ds.get("RescaleSlope", 1) or 1)
    intercept = float(ds.get("RescaleIntercept", 0) or 0)
    if (slope, intercept) != (1.0, 0.0):
        notes.append(f"rescale x {slope:g} + {intercept:g}")
    return arr.astype(np.float64) * slope + intercept


def _voi(x: np.ndarray, ds, notes: list[str]) -> np.ndarray | None:
    """Modality values -> [0, 1] (PS3.3 C.11.2): the file's window or VOI LUT, else p1-p99 (a
    min/max window would let one saturated lead marker crush the bone's contrast)."""
    centre, width = ds.get("WindowCenter"), ds.get("WindowWidth")
    if centre is not None and width is not None:
        c, w = _first(centre), _first(width)
        fn = str(ds.get("VOILUTFunction", "LINEAR") or "LINEAR").strip().upper()
        if fn == "SIGMOID" and w > 0:
            notes.append(f"window C={c:g} W={w:g} (SIGMOID)")
            return 1.0 / (1.0 + np.exp(-4.0 * (x - c) / w))
        if fn == "LINEAR_EXACT" and w > 0:
            notes.append(f"window C={c:g} W={w:g} (LINEAR_EXACT)")
            return np.clip((x - c) / w + 0.5, 0.0, 1.0)
        if fn == "LINEAR" and w >= 1:
            notes.append(f"window C={c:g} W={w:g}")
            y = (x - (c - 0.5)) / (w - 1) + 0.5
            low, high = c - 0.5 - (w - 1) / 2, c - 0.5 + (w - 1) / 2
            return np.where(x <= low, 0.0, np.where(x > high, 1.0, y))
        notes.append(f"window C={c:g} W={w:g} ({fn}) is not valid: ignored")
    elif "VOILUTSequence" in ds:
        from pydicom.pixels import apply_voi_lut

        bits = int(ds.VOILUTSequence[0].LUTDescriptor[2])
        notes.append(f"VOI LUT ({bits}-bit output)")
        out = apply_voi_lut(np.round(x).astype(np.int64), ds, index=0, prefer_lut=True)
        return np.asarray(out, np.float64) / (2**bits - 1)
    lo, hi = (float(v) for v in np.percentile(x, [1, 99]))
    if hi <= lo:  # a tiny or nearly flat image: the full range, if there is one
        lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return None
    notes.append(f"no window in the file: p1-p99 ({lo:g} to {hi:g})")
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)
