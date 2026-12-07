"""Cartilage thickness from a 3D label volume: pure, deterministic, spacing-aware (T-043).

Method (nearest-surface thickness, a standard robust estimator):
    interface  cartilage voxels that touch the underlying bone (6-neighbourhood)
    surface    cartilage voxels that touch anything that is neither cartilage nor that bone
               (joint space, the other cartilage plate, background)
    thickness  for every interface voxel: Euclidean distance (in mm, real anisotropic voxel
               spacing) to the nearest outer-surface voxel, + one voxel step along that
               direction (a 1-voxel-thick sheet has thickness ~1 voxel, not 0)

Distances come from scipy's exact Euclidean distance transform with `sampling=spacing`, which
tests check against a brute-force pure-numpy reference (D-010: keep a slow reference).

Regions: OAIZIB-CM splits tibial cartilage into medial (label 4) and lateral (5). Femoral
cartilage (2) is split at the mid-plane between the medial and lateral tibial cartilage
centroids along the left-right axis (axis 0 in RAS volumes), so "medial femoral" is the half
over the medial tibial plateau.

Labels follow OAIZIB-CM: 1 femur, 2 femoral cartilage, 3 tibia, 4 medial tibial cartilage,
5 lateral tibial cartilage. Missing structures give an explicit status, never a number.
"""

from __future__ import annotations

import numpy as np

FEMUR, FEM_CART, TIBIA, MED_TIB_CART, LAT_TIB_CART = 1, 2, 3, 4, 5
STRUCTURES = {
    "femoral_cartilage": (FEM_CART, FEMUR),
    "medial_tibial_cartilage": (MED_TIB_CART, TIBIA),
    "lateral_tibial_cartilage": (LAT_TIB_CART, TIBIA),
}
MIN_VOXELS = 50  # fewer cartilage voxels than this = not a measurable plate


def _shifts(mask: np.ndarray) -> list[np.ndarray]:
    """The 6 face-neighbour views of mask (padded with False)."""
    p = np.pad(mask, 1)
    out = []
    for ax in range(3):
        for d in (-1, 1):
            sl = [slice(1, -1)] * 3
            sl[ax] = slice(1 + d, p.shape[ax] - 1 + d)
            out.append(p[tuple(sl)])
    return out


def touches(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Voxels of a with at least one face neighbour in b."""
    nb = np.zeros_like(a, dtype=bool)
    for s in _shifts(b):
        nb |= s
    return a & nb


def interface_and_surface(cart: np.ndarray, bone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    other = ~(cart | bone)
    return touches(cart, bone), touches(cart, other)


def thickness_values(
    cart: np.ndarray, bone: np.ndarray, spacing: tuple[float, float, float]
) -> np.ndarray:
    """Thickness (mm) at every bone-cartilage interface voxel; empty if not measurable."""
    from scipy.ndimage import distance_transform_edt  # optional dependency: extra "knee"

    inter, surf = interface_and_surface(cart.astype(bool), bone.astype(bool))
    if not inter.any() or not surf.any():
        return np.zeros(0)
    dist, idx = distance_transform_edt(~surf, sampling=spacing, return_indices=True)
    pts = np.argwhere(inter)
    d = dist[tuple(pts.T)]
    near = idx[:, pts[:, 0], pts[:, 1], pts[:, 2]].T  # nearest surface voxel per point
    step = _voxel_step(pts, near, spacing)
    return d + step


def _voxel_step(pts: np.ndarray, near: np.ndarray, spacing) -> np.ndarray:
    """Length of one voxel along the point->surface direction (the voxel's own extent)."""
    v = (near - pts) * np.asarray(spacing)
    n = np.linalg.norm(v, axis=1)
    u = np.where(n[:, None] > 0, v / np.maximum(n, 1e-12)[:, None], [0, 0, 1.0])
    # ray through an axis-aligned box of size spacing: half-extent along u, twice
    with np.errstate(divide="ignore"):
        t = np.min(np.where(np.abs(u) > 1e-12, np.asarray(spacing) / np.abs(u), np.inf), axis=1)
    return t


def thickness_values_bruteforce(
    cart: np.ndarray, bone: np.ndarray, spacing: tuple[float, float, float]
) -> np.ndarray:
    """O(N*M) pure-numpy reference for tests (same definition, no scipy)."""
    inter, surf = interface_and_surface(cart.astype(bool), bone.astype(bool))
    p = np.argwhere(inter).astype(float)
    s = np.argwhere(surf).astype(float)
    if not len(p) or not len(s):
        return np.zeros(0)
    sp = np.asarray(spacing)
    d2 = (((p[:, None, :] - s[None, :, :]) * sp) ** 2).sum(-1)
    j = d2.argmin(1)
    near = s[j].astype(int)
    return np.sqrt(d2[np.arange(len(p)), j]) + _voxel_step(p.astype(int), near, spacing)


def _stats(t: np.ndarray, thin_mm: float) -> dict:
    return {
        "mean_mm": round(float(t.mean()), 2),
        "median_mm": round(float(np.median(t)), 2),
        "p5_mm": round(float(np.percentile(t, 5)), 2),
        "max_mm": round(float(t.max()), 2),
        "pct_below_thin": round(float((t < thin_mm).mean() * 100), 1),
        "n_points": int(len(t)),
    }


def femoral_split_plane(labels: np.ndarray) -> float | None:
    """Left-right (axis 0) coordinate between medial and lateral tibial cartilage centroids."""
    med, lat = np.argwhere(labels == MED_TIB_CART), np.argwhere(labels == LAT_TIB_CART)
    if len(med) < MIN_VOXELS or len(lat) < MIN_VOXELS:
        return None
    return float((med[:, 0].mean() + lat[:, 0].mean()) / 2)


def cartilage_thickness(
    labels: np.ndarray,
    spacing: tuple[float, float, float],
    structure: str,
    *,
    thin_mm: float = 1.5,
) -> dict:
    """Regional thickness stats for one structure (see STRUCTURES). Explicit status on failure.

    femoral_cartilage also returns medial/lateral sub-regions (split over the tibial plateaus).
    """
    if structure not in STRUCTURES:
        return {"status": "UNKNOWN_STRUCTURE", "structure": structure, "known": list(STRUCTURES)}
    cart_label, bone_label = STRUCTURES[structure]
    cart, bone = labels == cart_label, labels == bone_label
    if cart.sum() < MIN_VOXELS:
        return {"status": "NOT_FOUND", "structure": structure}
    if bone.sum() < MIN_VOXELS:
        return {"status": "NO_BONE", "structure": structure}
    t_all = thickness_values(cart, bone, spacing)
    if not len(t_all):
        return {"status": "NO_INTERFACE", "structure": structure}
    out = {"status": "OK", "structure": structure, "thin_threshold_mm": thin_mm}
    out.update(_stats(t_all, thin_mm))
    if structure == "femoral_cartilage":
        plane = femoral_split_plane(labels)
        if plane is None:
            out["regions"] = "UNAVAILABLE: tibial cartilage plates missing"
        else:
            med_side = np.argwhere(labels == MED_TIB_CART)[:, 0].mean() < plane
            inter, _ = interface_and_surface(cart, bone)
            x = np.argwhere(inter)[:, 0]
            is_med = (x < plane) if med_side else (x >= plane)
            regions = {}
            for name, sel in (("medial", is_med), ("lateral", ~is_med)):
                if sel.sum() >= MIN_VOXELS:
                    regions[name] = _stats(t_all[sel], thin_mm)
            out["regions"] = regions
    return out
