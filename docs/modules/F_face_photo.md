# Module F: face photo (jaw profile, sleep-apnea score)

_2026-12-23 (session 13), T-080, D-046. A test the owner asked for: can new face models help a
jaw surgeon? Results and limits: `docs/experiments/T-080.md`. Research use only._

## Job
Given a side photo, a front photo or a short video of one face, describe the profile in numbers
that a jaw surgeon also uses, each with its error and its place in a reference group. Given five
answers, add a published sleep-apnea score. Say plainly what a photo cannot show.

**Analogy:** a tailor's tape, not a doctor. It measures and compares, and it does not diagnose.

## Pipeline

```
side / front photo, or a video                                  five answers
        │                                                      (neck, BMI, snoring, age, sex)
        ▼  scripts/face/photo_to_head.py  (own environment, on the laptop)      │
   GMR: photo → 3D head (17,821 points)                                         │
   GLR: 24 marked points on the midline, side photos only                       │
        │                                                                       │
        ├─► head.html  turn the head in the browser     head.obj for 3D programs│
        ▼                                                                       ▼
   head file (.npz) ──► measure_face_profile ──► FaceReport ◄── sleep_apnea_score (NoSAS)
                        tools/face_tools.py          │
                        + reference table            └─► grounding gate ─► lines on the photo
```

- The first step runs Google's code (GNM, Apache 2.0) in its own environment, so our package
  gets no new heavy dependency. The head file is the only thing that crosses over.
- Everything after it is ours: numpy, no network, no GPU, under a second.
- A photo never leaves the computer. Keep it in `data/face/`: the rest of the project folder is
  public on GitHub or mirrored to Drive. After the first run (it downloads the models) the script works
  with the network switched off.

## What it measures

| Number | Plain meaning | From | A surgeon's name for it |
|---|---|---|---|
| `convexity_deg` | how far the chin sits behind (+) or in front of (−) the line of the upper face | side | facial convexity (N'-Sn-Pog') |
| `upper/lower_lip_to_e_line_mm` | lips in front of (+) or behind (−) the line from nose tip to chin | side, front | E-line distance (Ricketts) |
| `lip_step_ratio` | lower lip ahead of the upper lip, as a share of the face height | side | lip step |
| `nasolabial_deg` | angle between nose and upper lip | side | nasolabial angle |
| `neck_deg` | angle between chin and neck; it changes when the head is bent | side | cervicomental angle |
| `chin_offset_mm` | chin beside the middle of the face, + = person's left | front | chin deviation |
| `bite` | always `NOT_VISIBLE` | — | overjet needs teeth |

Each number comes with `..._error_...` (typical error against 3D scans) and `..._percentile`
(place among 256 volunteers, read the same way). `jaw_pattern` is `CHIN_FORWARD`, `CHIN_BACK`
(the outer tenths) or `WITHIN_USUAL_RANGE`, which **is not an all-clear**.

**Never guesses:** `FACE_CUT_OFF`, `CHIN_HIDDEN`, `MOUTH_OPEN`, `UNSUPPORTED_VIEW`,
`DUPLICATE_VIEW`, `INVALID_HEAD`, `UNKNOWN_MODEL`; single numbers: `NOT_RELIABLE_FROM_PHOTO`,
`NEEDS_SIDE_PHOTO`, `NEEDS_FRONT_PHOTO`, `NOT_FOUND`.

**How to take the photo:** one from the side, one from the front, camera at eye level. Lips
closed without pressing, teeth together, head upright, looking straight ahead. Whole head and neck
in the picture. A full beard hides the chin, and then the tool refuses. iPhone photos (HEIC) and
videos work too: the script saves a PNG next to the head, and `--photo` needs that PNG.

## What jaw surgeons can change (background, not advice)
The question "what could be done for the looks" has two parts. The tool answers the first one:
how this profile differs from others. The second one belongs to a surgeon, with an examination,
teeth models and an X-ray or CT. A photo cannot tell a small chin from a small lower jaw.

| Profile shows | Often behind it | Operations surgeons consider | What studies report |
|---|---|---|---|
| chin back, bite normal | short chin | moving the chin bone (genioplasty) or an implant | 1,126 patients: skin follows the bone by 85%, an implant by 66%. Implant infections up to 23.8%. Lasting numbness in 7.4-12.5% after bone surgery [1] |
| chin back, upper teeth far ahead | short lower jaw (class II) | moving the lower jaw forward (BSSO) | quality of life improves after jaw surgery (22 studies, 1,482 people) [2] |
| chin forward, underbite | long lower or short upper jaw (class III) | upper jaw forward (Le Fort I), lower jaw back, or both | the same review: the gain is larger in class III [2] |
| chin to one side | uneven jaw growth, or posture | both jaws, after a 3D scan | not looked up |
| sleep apnea, with a jaw that sits back | narrow airway | both jaws forward (MMA) | 518 patients: apnea halved or better in 85.5%, gone in 38.5% [3] |

Two limits set on purpose:
- **No beauty score.** In two studies of Chinese patients, the preferred profile differed between
  men and women [4], and jaw measurements explained only 33-43% of the ratings [5].
- **No "after surgery" picture.** The models cannot predict how skin follows bone, and a
  realistic picture of one's own new face would read as a promise.

Sources (found through PubMed): [1] Kauke-Navarro 2025, [10.1093/asjof/ojaf048](https://doi.org/10.1093/asjof/ojaf048) ·
[2] Lin 2025, [10.1093/ejo/cjaf034](https://doi.org/10.1093/ejo/cjaf034) ·
[3] Zaghi 2016, [10.1001/jamaoto.2015.2678](https://doi.org/10.1001/jamaoto.2015.2678) (success = AHI down by more than half and below 20 per hour) ·
[4] Feng 2025, [10.1097/SCS.0000000000011763](https://doi.org/10.1097/SCS.0000000000011763) ·
[5] Yu 2016, [10.1097/SCS.0000000000002444](https://doi.org/10.1097/SCS.0000000000002444)

## Sleep apnea
`sleep_apnea_score` is NoSAS (0-17 points, at risk from 8). The face numbers do **not** enter it:
studies link neck and jaw shape to apnea (T-080, "Sleep apnea"), but we have no photos with sleep
tests to check a formula of our own. Only a sleep study can confirm or exclude it.

## Data

| Data | What | Licence | Where |
|---|---|---|---|
| Ava-256 (Meta) | 256 volunteers: photo and 3D scan of the same moment | CC BY-NC 4.0, consent for capture and sharing | `data/` only; group statistics in `configs/calibration/face-gnm3-gmr-vitl.json` |
| Aariz (Khalid 2025) | 1,000 jaw X-rays, 29 expert points | CC BY; no attempt to identify people | points in `data/`, no images |

## Next
- **T-081 (proposed): the jaw on side X-rays.** Bone and teeth are visible there, the data is open,
  and the spine's point-finding model fits. That would be a real measurement of class II, class
  III and the bite.
- IDEAS F-2 (own phone photos as a test), F-3 (browser version), F-4 (a class III score).
