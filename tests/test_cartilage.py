"""T-043 cartilage thickness on synthetic shapes of KNOWN thickness (module B doc)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from orthoagent.tools.cartilage import (  # noqa: E402
    FEM_CART,
    FEMUR,
    LAT_TIB_CART,
    MED_TIB_CART,
    TIBIA,
    cartilage_thickness,
    thickness_values,
    thickness_values_bruteforce,
)


def slab(t_vox: int, spacing=(1.0, 1.0, 1.0), shape=(12, 12, 20)):
    lab = np.zeros(shape, np.uint8)
    lab[:, :, :6] = FEMUR
    lab[:, :, 6 : 6 + t_vox] = FEM_CART
    return lab


def shell(r_bone_mm: float, t_mm: float, spacing):
    n = [int(np.ceil(2 * (r_bone_mm + t_mm + 3) / s)) for s in spacing]
    grids = np.meshgrid(
        *[(np.arange(k) - k / 2 + 0.5) * s for k, s in zip(n, spacing, strict=True)], indexing="ij"
    )
    r = np.sqrt(sum(g**2 for g in grids))
    lab = np.zeros(n, np.uint8)
    lab[r < r_bone_mm] = FEMUR
    lab[(r >= r_bone_mm) & (r < r_bone_mm + t_mm)] = FEM_CART
    return lab


@pytest.mark.parametrize("t", [1, 3, 5])
def test_slab_thickness_is_exact(t):
    lab = slab(t, spacing=(1, 1, 0.5))
    v = thickness_values(lab == FEM_CART, lab == FEMUR, (1, 1, 0.5))
    assert np.allclose(v, t * 0.5)


@pytest.mark.parametrize("spacing", [(0.5, 0.5, 0.5), (0.7, 0.365, 0.365)])
def test_spherical_shell_of_known_thickness(spacing):
    lab = shell(8.0, 2.0, spacing)
    v = thickness_values(lab == FEM_CART, lab == FEMUR, spacing)
    assert abs(np.median(v) - 2.0) < max(spacing) * 0.75, (np.median(v), spacing)


def test_edt_matches_bruteforce_reference():
    spacing = (0.7, 0.4, 0.4)
    lab = shell(3.0, 1.5, spacing)
    a = thickness_values(lab == FEM_CART, lab == FEMUR, spacing)
    b = thickness_values_bruteforce(lab == FEM_CART, lab == FEMUR, spacing)
    assert len(a) == len(b) > 50 and np.allclose(a, b)


def knee():
    """Femur above, tibia below, two tibial plates side by side along axis 0 (left-right)."""
    lab = np.zeros((40, 20, 30), np.uint8)
    lab[:, :, 18:] = FEMUR
    lab[:, :, 15:18] = FEM_CART  # 3 voxels = 1.5 mm at 0.5 mm
    lab[:20, :, 14:15] = 0
    lab[:, :, :10] = TIBIA
    lab[:20, :, 10:12] = MED_TIB_CART  # medial: 2 voxels = 1.0 mm
    lab[20:, :, 10:14] = LAT_TIB_CART  # lateral: 4 voxels = 2.0 mm
    return lab


def test_regional_stats_and_statuses():
    lab, sp = knee(), (0.5, 0.5, 0.5)
    med = cartilage_thickness(lab, sp, "medial_tibial_cartilage")
    lat = cartilage_thickness(lab, sp, "lateral_tibial_cartilage")
    assert med["status"] == "OK" and med["median_mm"] == 1.0 and med["pct_below_thin"] == 100.0
    assert lat["median_mm"] == 2.0 and lat["pct_below_thin"] < 15  # plate edge voxels
    fem = cartilage_thickness(lab, sp, "femoral_cartilage")
    assert fem["median_mm"] == 1.5 and set(fem["regions"]) == {"medial", "lateral"}
    no_med = lab.copy()
    no_med[no_med == MED_TIB_CART] = 0
    assert cartilage_thickness(no_med, sp, "medial_tibial_cartilage")["status"] == "NOT_FOUND"
    assert "UNAVAILABLE" in cartilage_thickness(no_med, sp, "femoral_cartilage")["regions"]
    assert cartilage_thickness(lab, sp, "patella")["status"] == "UNKNOWN_STRUCTURE"
