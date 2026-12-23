"""Visual receipts (T-062): the geometry behind every measured number, drawn on the user's image.

    tool calls ─► receipts() ─► [{call_id, tool, shape: box | line, points, label, value, ...}]
                                 plain data in the image's original pixels (JSON: the web canvas
                                 T-069 and a MedOS viz_bundle T-071 can draw the same list)
                      └─► render_overlay(image, receipts) ─► RGB, same size, legend + caution

The report cites call ids; each receipt carries the call id and the number it stands for, so a
reader can check "6.53° [r2]" against the two lines it came from. Tools already return their
geometry in the image's original pixels (T-060), so nothing is re-computed here. A number
without geometry gets no receipt: a negative detection, a classifier alone (no box),
UNAVAILABLE, NO_FRAGMENTS, or a failed call.

Pure numpy; Pillow is imported only to draw.
"""

from __future__ import annotations

import numpy as np

BOX = (255, 196, 0)  # amber: where the detector puts the fracture
PROXIMAL = (0, 200, 255)  # cyan: the proximal fragment's axis
DISTAL = (255, 64, 200)  # magenta: the distal fragment's axis, labelled with the angle
PROFILE = (0, 200, 255)  # cyan: bridge of the nose - base of the nose - chin (T-080)
E_LINE = (255, 150, 60)  # orange: nose tip - chin (T-080)
_COLOR = {"proximal": PROXIMAL, "distal": DISTAL, "profile": PROFILE, "e_line": E_LINE}
CAUTION = "orthoagent research prototype, not for diagnosis"
LEGEND = "amber: fracture box | cyan: proximal axis | magenta: distal axis + angle"
FACE_LEGEND = "cyan: nose bridge - nose base - chin | orange: nose tip - chin"


def _pair(points) -> list[list[float]]:
    return [[float(v) for v in p] for p in points]


def receipts(calls: list[dict]) -> list[dict]:
    """calls: [{call_id, tool, output}] as the agent made them -> receipts, in call order."""
    out: list[dict] = []
    for call in calls:
        o, cid, tool = call.get("output") or {}, call["call_id"], call["tool"]
        if tool == "detect_fracture" and o.get("fracture_present") and o.get("box_xyxy"):
            x0, y0, x1, y1 = (float(v) for v in o["box_xyxy"])
            p = o["probability"]
            out.append(
                {
                    "call_id": cid,
                    "tool": tool,
                    "shape": "box",
                    "points": [[x0, y0], [x1, y1]],
                    "value": p,
                    "label": f"fracture {p} [{cid}]",
                }
            )
        elif tool == "measure_angulation" and o.get("status") == "OK":
            bones = o.get("bones")
            if bones:  # per bone (wrists): only the bones that were measured
                pairs = [(b, d) for b, d in bones.items() if (d or {}).get("status") == "OK"]
            else:
                pairs = [(None, o)]
            for bone, d in pairs:
                angle = d["angulation_deg"]
                name = f"{bone} " if bone else ""
                for role in ("proximal", "distal"):
                    r = {
                        "call_id": cid,
                        "tool": tool,
                        "shape": "line",
                        "role": role,
                        "points": _pair(d[f"{role}_axis"]),
                        "label": f"{name}{angle}° [{cid}]" if role == "distal" else "",
                    }
                    if bone:
                        r["bone"] = bone
                    if role == "distal":
                        r["value"] = angle
                    out.append(r)
        elif tool == "measure_face_profile" and o.get("status") == "OK":
            out += [r for view, g in o["geometry"].items() for r in _face_lines(cid, view, g, o)]
    return out


def _face_lines(cid: str, view: str, g: dict, o: dict) -> list[dict]:
    """The bend nose bridge - nose base - chin as two lines, and nose tip - chin (T-080). The
    chin angle is written only on the view it was measured on."""
    bridge, base, chin = _pair(g["profile_px"])
    same = {"call_id": cid, "tool": "measure_face_profile", "shape": "line", "view": view}
    out = [
        {**same, "role": "profile", "points": [bridge, base], "label": ""},
        {**same, "role": "profile", "points": [base, chin], "label": ""},
        {**same, "role": "e_line", "points": _pair(g["e_line_px"]), "label": ""},
    ]
    if view == "side" and "convexity_deg" in o:
        out[1] |= {"label": f"{o['convexity_deg']}° [{cid}]", "value": o["convexity_deg"]}
    return out


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError, ImportError):  # Pillow without FreeType: the bitmap font
        return ImageFont.load_default()


def _label(draw, xy: tuple[float, float], text: str, color, font, size: tuple[int, int]) -> None:
    """Text on a dark plate, kept inside the image."""
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    tw, th = right - left + 4, bottom - top + 4
    x = min(max(xy[0], 0), max(size[0] - tw, 0))
    y = min(max(xy[1], 0), max(size[1] - th, 0))
    draw.rectangle([x, y, x + tw, y + th], fill=(0, 0, 0))
    draw.text((x + 2 - left, y + 2 - top), text, fill=color, font=font)


def render_overlay(image: np.ndarray, rs: list[dict]) -> np.ndarray:
    """float32 (H, W) in [0, 1] + receipts -> uint8 (H, W, 3): the receipts drawn at their
    coordinates (no anti-aliasing, so colours are exact), a footer with the caution and legend."""
    from PIL import Image, ImageDraw

    h, w = image.shape
    grey = np.round(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    im = Image.fromarray(np.repeat(grey[:, :, None], 3, axis=2))
    draw = ImageDraw.Draw(im)
    width = max(2, round(max(h, w) / 400))
    font = _font(max(10, round(max(h, w) / 60)))
    labels = []  # drawn after every shape, so no line crosses a number
    for r in rs:
        (x0, y0), (x1, y1) = r["points"]
        if r["shape"] == "box":
            draw.rectangle([x0, y0, x1, y1], outline=BOX, width=width)
            _, t, _, b = draw.textbbox((0, 0), r["label"], font=font)
            labels.append(((x0, y0 - (b - t) - 6), r["label"], BOX))
        else:
            color = _COLOR[r["role"]]
            draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
            if r["label"]:
                labels.append(((x1 + 2 * width, y1), r["label"], color))
    for xy, text, color in labels:
        _label(draw, xy, text, color, font, (w, h))
    face = any(r.get("role") in ("profile", "e_line") for r in rs)
    _footer(draw, font, (w, h), FACE_LEGEND if face else LEGEND)
    return np.asarray(im)


def _footer(draw, font, size: tuple[int, int], legend: str) -> None:
    w, h = size
    text = f"{CAUTION} | {legend}"
    if draw.textlength(text, font=font) > w - 4:
        text = CAUTION
    _, t, _, b = draw.textbbox((0, 0), text, font=font)
    band = b - t + 4
    draw.rectangle([0, h - band, w, h], fill=(0, 0, 0))
    draw.text((2, h - band + 2 - t), text, fill=(255, 255, 255), font=font)
