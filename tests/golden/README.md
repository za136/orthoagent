# Golden fixtures (T-068, D-045)

These are "input → expected output" cases, written by the Python code, which stays the truth.
The browser port (`web/`, T-069) must reproduce every case. If it drifts, a test fails.

| File | Python | The traps a port must keep |
|---|---|---|
| `rounding.json` | `round` | exact ties go to even: 12.25 → 12.2, 2.5 → 2 |
| `letterbox.json` | `Letterbox` fit, mappings, `apply` | the size uses that `round`; Pillow's resampler |
| `heads.json` | `softmax`, `sigmoid`, `centernet_peaks` | 3 × 3 peaks; ties in reading order; float32 |
| `fracture.json` | `detector_boxes`, `fuse_fracture`, `fracture_output`, the chain | the decision on the fused raw score; tool rounding |
| `axes.json` | `clean_mask`, `fragment_mask`, `axis_bones`, `bone_output` | float32 thresholds; opening before closing; the closing erodes the image edge |
| `geometry.json` | `line_angle_deg`, `fit_axis`, `angulation_from_masks`, `displacement` | axis endpoint order (upper end first) |
| `cobb.json` | `cobb_angles` | statuses; ties go to the top-most pair |

Each file starts with `notes`, the semantics in words. After that comes one case per line:
`{"name", "function", "args", "expected", "tol"}`.

- **Pass rule:** `matches(expected, actual, tol)` in `src/orthoagent/evals/golden.py` must
  come back empty. That means:
  - the same structure;
  - strings, booleans and null exactly;
  - numbers within the case's absolute `tol`.

  An error is `{"error": "ValueError"}`.
- **Encoding:**
  - masks are row strings (`#` on, `.` off);
  - non-finite numbers are the strings `"NaN"`, `"Infinity"` and `"-Infinity"`;
  - float32 inputs hold only values that are exact in float32.
- **Inputs are synthetic and seeded.** The generator reads no file (a test checks this), so no
  dataset row can enter git (D-023).
- **When a change in the code moves a number:**
  1. run `uv run orthoagent golden`;
  2. commit the changed files with the change; `tests/test_golden.py` fails until you do;
  3. the TypeScript port then follows.

  `uv run orthoagent golden --check` compares without writing.
