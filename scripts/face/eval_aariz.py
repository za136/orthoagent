# /// script
# requires-python = ">=3.12"
# dependencies = ["orthoagent", "requests>=2.32"]
# [tool.uv.sources]
# orthoagent = { path = "../..", editable = true }
# ///
"""T-080: what does a face profile tell about the jaw bones? 1,000 orthodontic patients.

    uv run scripts/face/eval_aariz.py fetch     the points experts marked (20 MB of a 5 GB zip;
                                                no X-ray images)
    uv run scripts/face/eval_aariz.py report    1. with a perfect side view: the ceiling
                                                2. with a photo: the same, blurred by the errors
                                                   that eval_ava.py measured

On a jaw X-ray the skin is visible too, so each patient has both the profile and the truth:
class III (the lower jaw ahead of the upper: angle ANB below 0), class II (behind: ANB above 4)
and underbite (the lower front teeth ahead of the upper).

Data: Aariz (Khalid et al. 2025, doi:10.1038/s41597-025-05542-3, CC BY; "users must refrain from
any attempts at re-identification of individuals"). The senior expert's points are used: the
junior's contain a few slips (one overjet of -66 mm).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

from orthoagent.core.fsutil import atomic_write_text

ZIP = "https://ndownloader.figshare.com/files/51041642"
HOME = Path(__file__).resolve().parents[2]
FEATURES = ("chin angle", "nose angle", "upper lip", "lower lip", "lip step", "nose-lip angle")
CLASS_III_BELOW, CLASS_II_ABOVE = 0.0, 4.0  # ANB in degrees


def fetch(path: Path) -> None:
    from remote_zip import open_zip

    z = open_zip(ZIP, block=1 << 22)
    names = [n for n in z.namelist() if n.endswith(".json") and "Cephalometric Landmarks" in n]
    rows = []
    for name in sorted(names, key=lambda n: z.getinfo(n).header_offset):
        d = json.loads(z.read(name))
        points = {p["symbol"]: [p["value"]["x"], p["value"]["y"]] for p in d["landmarks"]}
        reader = name.split("/")[4].split()[0].lower()
        rows.append({"id": d["ceph_id"], "reader": reader, "lm": points})
    table = z.read("Aariz/cephalogram_machine_mappings.csv").decode()
    machines = list(csv.DictReader(io.StringIO(table)))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({"rows": rows, "machines": machines}))
    print(f"{len(rows)} readings -> {path}")


# ── geometry on image points (x to the right = forward, y down), one row per patient ──────────


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _angle(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    a, b = p - q, r - q
    return np.degrees(np.arctan2(np.abs(_cross(a, b)), (a * b).sum(1)))


def _bend(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    a, b = q - p, r - q
    return np.degrees(np.arctan2(_cross(a, b), (a * b).sum(1)))


def _in_front(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return -_cross(_unit(b - a), v - a)


def patients(path: Path) -> dict[str, np.ndarray]:
    data = json.loads(path.read_text())
    rows = sorted((r for r in data["rows"] if r["reader"] == "senior"), key=lambda r: r["id"])
    p = {k: np.array([r["lm"][k] for r in rows], dtype=float) for k in rows[0]["lm"]}
    size = {m["cephalogram_id"]: float(m["pixel_size"]) for m in data["machines"]}
    mm = np.array([size[r["id"]] for r in rows])
    n, nose, base, chin = p["N`"], p["Pn"], p["Sn"], p["Pog`"]
    height = np.linalg.norm(n - chin, axis=1)
    bite = _unit((p["UIT"] + p["LIT"]) / 2 - (p["UMT"] + p["LMT"]) / 2)  # molars -> front teeth
    x = [
        _bend(n, base, chin),
        _bend(n, nose, chin),
        _in_front(p["Ls"], nose, chin) / height,
        _in_front(p["Li"], nose, chin) / height,
        (_in_front(p["Li"], n, base) - _in_front(p["Ls"], n, base)) / height,
        _angle(nose, base, p["Ls"]),
    ]
    return {
        "x": np.column_stack(x),
        "anb": _angle(p["S"], p["N"], p["A"]) - _angle(p["S"], p["N"], p["B"]),
        "overjet_mm": ((p["UIT"] - p["LIT"]) * bite).sum(1) * mm,
    }


def volunteers(path: Path, view: str) -> tuple[np.ndarray, np.ndarray]:
    """The same six numbers of the volunteers with a usable photo: on the scan, on the photo."""

    def six(m: dict) -> list[float]:
        h = m["face_height_mm"]
        lips = [m["upper_lip_to_e_line_mm"] / h, m["lower_lip_to_e_line_mm"] / h]
        tail = [m["lip_step_ratio"], m["nasolabial_deg"]]
        return [m["convexity_deg"], m["nose_angle_deg"], *lips, *tail]

    from eval_ava import usable

    rows = list(json.loads(path.read_text()).values())
    pairs = [(r["scan"], usable(r, view)) for r in rows]
    pairs = [(scan, photo) for scan, photo in pairs if photo is not None]
    return np.array([six(s) for s, _ in pairs]), np.array([six(p) for _, p in pairs])


# ── statistics ────────────────────────────────────────────────────────────────────────────


def auc(s: np.ndarray, y: np.ndarray) -> float:
    """Chance that a random patient with the finding scores higher than one without it."""
    values, where, count = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[where]
    k = y.sum()
    return float((rank[y].sum() - k * (k + 1) / 2) / (k * (len(y) - k)))


def _logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    z = np.column_stack([np.ones(len(x)), x])
    w, penalty = np.zeros(z.shape[1]), ridge * np.eye(z.shape[1])
    penalty[0, 0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-z @ w))
        step = np.linalg.solve(
            (z * (p * (1 - p))[:, None]).T @ z + penalty, z.T @ (p - y) + penalty @ w
        )
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def out_of_fold(x: np.ndarray, y: np.ndarray, who: np.ndarray, rng) -> np.ndarray:
    """All six numbers combined; every patient is scored by a formula that never saw them
    (`who` keeps a patient who was drawn twice on one side)."""
    x = (x - x.mean(0)) / x.std(0)
    fold, s = np.empty(len(y), int), np.zeros(len(y))
    for c in (False, True):
        people = rng.permutation(np.unique(who[y == c]))
        of = {p: i % 10 for i, p in enumerate(people)}
        fold[y == c] = [of[p] for p in who[y == c]]
    for k in range(10):
        w = _logistic(x[fold != k], y[fold != k].astype(float))
        s[fold == k] = w[0] + x[fold == k] @ w[1:]
    return s


def caught(s: np.ndarray, y: np.ndarray, specificity: float) -> float:
    return float((s[y] > np.quantile(s[~y], specificity)).mean())


def report(a: argparse.Namespace) -> None:
    d = patients(a.data / "aariz.json")
    x, anb, n = d["x"], d["anb"], len(d["anb"])
    findings = {
        "class III": (anb < CLASS_III_BELOW, -1.0),  # the chin angle gets smaller
        "underbite": (d["overjet_mm"] < 0, -1.0),
        "class II": (anb > CLASS_II_ABOVE, 1.0),  # and larger
    }
    c3, bite = findings["class III"][0], findings["underbite"][0]
    print(f"{n} patients: " + ", ".join(f"{y.sum()} {k}" for k, (y, _) in findings.items()))
    print(f"class III with a normal bite: {(c3 & ~bite).sum()}; "
          f"underbite without class III: {(bite & ~c3).sum()}")  # fmt: skip
    line = np.column_stack([np.ones(n), (x - x.mean(0)) / x.std(0)])
    hat = line @ np.linalg.pinv(line)
    off = (anb - hat @ anb) / (1 - np.diag(hat))
    flat = (anb - anb.mean()) * n / (n - 1)
    print(f"bone angle ANB read off the face: error {np.abs(off).mean():.2f} deg, "
          f"guessing the average {np.abs(flat).mean():.2f} deg")  # fmt: skip

    views = {"perfect side view": None}
    if a.volunteers.exists():
        views |= {f"{v} photo": volunteers(a.volunteers, v) for v in ("side", "front")}
    out: dict = {}
    for name, (y, sign) in findings.items():
        print(f"\n{name}: {y.sum()} of {n}{'':12}chin angle only: AUC [95%], caught at 80%/90% "
              "specificity | six numbers | the tool's own rule: caught, right")  # fmt: skip
        for view, pair in views.items():
            rng, rows = np.random.default_rng(0), []
            for draw in range(a.draws):
                i = rng.integers(0, n, n)
                xb, yb, rule = x[i], y[i], [np.nan] * 3
                if pair is not None:
                    # one volunteer = one whole error: how the photo's six numbers differ from
                    # the straight line through the scans' numbers
                    truth, said = pair
                    m = rng.integers(0, len(truth), len(truth))
                    fit = np.array([np.polyfit(truth[m, j], said[m, j], 1) for j in range(6)])
                    error = said[m] - (truth[m] * fit[:, 0] + fit[:, 1])
                    xb = xb * fit[:, 0] + fit[:, 1] + error[rng.integers(0, len(m), n)]
                    low, high = np.quantile(said[m, 0], [0.1, 0.9])
                    flag = xb[:, 0] <= low if sign < 0 else xb[:, 0] >= high
                    rule = [flag[yb].mean(), yb[flag].mean(), flag[~yb].mean()]
                one = sign * xb[:, 0]
                row = [auc(one, yb), caught(one, yb, 0.8), caught(one, yb, 0.9), *rule]
                if draw % 5 == 0:
                    six = out_of_fold(xb, yb, i, rng)
                    row += [auc(six, yb), caught(six, yb, 0.8), caught(six, yb, 0.9)]
                else:
                    row += [np.nan] * 3
                rows.append(row)
            r = np.array(rows)
            seen = ~np.isnan(r).all(0)
            mean, ci = np.full(9, np.nan), np.full((2, 9), np.nan)
            mean[seen] = np.nanmean(r[:, seen], 0)
            ci[:, seen] = np.nanpercentile(r[:, seen], [2.5, 97.5], axis=0)
            keys = ("auc", "caught80", "caught90", "rule_caught", "rule_right", "rule_false_alarm")
            keys += ("auc6", "caught80_6", "caught90_6")
            out[f"{name}.{view}"] = {
                k: {"mean": round(float(mean[j]), 3), "ci95": ci[:, j].round(3).tolist()}
                for j, k in enumerate(keys) if seen[j]
            }  # fmt: skip
            tool = "" if pair is None else f"  | {mean[3]:.0%} caught, {mean[4]:.0%} right"
            print(f"   {view:18} {mean[0]:.2f} [{ci[0, 0]:.2f}, {ci[1, 0]:.2f}] {mean[1]:4.0%}/"
                  f"{mean[2]:.0%} | {mean[6]:.2f} [{ci[0, 6]:.2f}, {ci[1, 6]:.2f}] {mean[7]:4.0%}/"
                  f"{mean[8]:.0%}{tool}", flush=True)  # fmt: skip
    if a.json:
        atomic_write_text(Path(a.json), json.dumps(out, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["fetch", "report"])
    ap.add_argument("--data", type=Path, default=HOME / "data" / "face")
    ap.add_argument("--volunteers", type=Path, default=None, help="measured.json of eval_ava.py")
    ap.add_argument("--draws", type=int, default=400, help="bootstrap draws")
    ap.add_argument("--json", default=None, help="write the results here")
    a = ap.parse_args()
    a.volunteers = a.volunteers or a.data / "ava256" / "measured.json"
    if a.step == "fetch":
        fetch(a.data / "aariz.json")
    else:
        report(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
