"""The words of a report that a tool has to back (G-18, D-049).

A report can lie without a single number: "left hip" on a picture nobody located. The rule is the
one for numbers: a body part comes from a tool output, which names it or measures something that
lies in it. The gate (grounding.py) asks; this module only knows the words. English only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

# body part -> the other words for it
_PARTS: dict[str, tuple[str, ...]] = {
    part: (part, *words.split())
    for part, words in {
        # head and trunk
        "skull": "cranium cranial",
        "jaw": "jaws mandible mandibular maxilla maxillary",
        "chin": "",
        "nose": "nasal",
        "lip": "lips",
        "neck": "cervical",
        "rib": "ribs",
        "sternum": "sternal",
        "chest": "thorax",
        "spine": "spinal vertebra vertebrae vertebral",
        "thoracic": "",
        "lumbar": "",
        "sacrum": "sacral coccyx",
        "pelvis": "pelvic acetabulum acetabular iliac",
        # arm
        "clavicle": "clavicles clavicular collarbone",
        "scapula": "scapular",
        "shoulder": "shoulders glenoid",
        "humerus": "humeral",
        "arm": "arms",
        "elbow": "elbows olecranon",
        "forearm": "forearms",
        "radius": "radial radii",
        "ulna": "ulnar",
        "wrist": "wrists",
        "carpus": "carpal carpals scaphoid lunate triquetrum capitate hamate trapezium pisiform",
        "hand": "hands",
        "metacarpal": "metacarpals",
        "finger": "fingers thumb phalanx phalanges phalangeal",
        # leg
        "hip": "hips",
        "femur": "femoral thigh",
        "knee": "knees",
        "patella": "patellar kneecap",
        "tibia": "tibial tibias shin",
        "fibula": "fibular",
        "leg": "legs",
        "ankle": "ankles malleolus malleolar",
        "heel": "calcaneus calcaneal",
        "talus": "talar",
        "foot": "feet midfoot forefoot",
        "metatarsal": "metatarsals tarsal navicular cuboid",
        "toe": "toes",
        # soft tissue
        "cartilage": "cartilages",
        "meniscus": "menisci meniscal",
        "ligament": "ligaments",
        "tendon": "tendons",
        "muscle": "muscles",
    }.items()
}
_PART_OF_WORD = {w: part for part, words in _PARTS.items() for w in words}

# A tool that returns this key measured something that lies in these parts.
_LIES_IN = {
    "bones": {"wrist", "forearm"},  # radius and ulna (A-x14)
    "structure": {"knee"},
    "volumes_ml": {"knee"},
    "grade_name": {"knee"},
    "main_deg": {"spine"},
    "jaw_pattern": {"jaw", "chin", "nose", "lip"},
}


def _words_in(obj: Any) -> Iterator[str]:
    """Every word in the keys and text values of a tool output ("femoral_cartilage" is two)."""
    if isinstance(obj, str):
        yield from re.findall(r"[a-z]+", obj.lower())
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if k != "case_id":
                yield from _words_in(str(k))
                yield from _words_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _words_in(v)


def known_parts(outputs: Iterable[Mapping]) -> set[str]:
    """The body parts these tool outputs name, or measure something in."""
    outputs = list(outputs)
    known = {_PART_OF_WORD[w] for w in _words_in(outputs) if w in _PART_OF_WORD}
    for o in outputs:
        known.update(*(parts for key, parts in _LIES_IN.items() if key in o))
    return known


# Words a `region` may hold without naming a place, mostly from stored model runs (T-083).
_NO_PLACE = {
    "unspecified", "unspec", "unknown", "undetermined", "unlisted", "unclear", "none", "null",
    "na", "n", "a", "x", "not", "no", "specified", "stated", "provided", "given", "available",
    "applicable", "assessed", "determined", "reported", "the", "an", "of", "in", "or", "and",
    "all", "any", "entire", "whole", "complete", "full", "overall", "general", "global", "image",
    "images", "picture", "photo", "view", "radiograph", "radiographs", "xray", "ray", "film",
    "scan", "study", "series", "case", "body", "region", "area", "site", "location", "anatomical",
    "assessment", "detector", "bbox", "box", "bone", "bones", "skeleton", "skeletal",
    "musculoskeletal", "fracture", "fractures", "fractured",
}  # fmt: skip
# Words that place something within a bone: fine next to a known part, no place without one.
_WITHIN_A_BONE = {
    "distal", "proximal", "mid", "middle", "shaft", "head", "end", "third", "joint", "metaphysis",
    "diaphysis", "epiphysis", "styloid", "process",
}  # fmt: skip


def unknown_places(region: str, outputs: Iterable[Mapping]) -> list[str]:
    """The words of a `region` that no output backs. A word this module does not know counts as
    a place: "unspecified" is always an honest answer."""
    known = known_parts(outputs)
    words = re.findall(r"[^\W\d_]+", region.lower())
    named = {w for w in words if _PART_OF_WORD.get(w) in known}
    fine = named | _NO_PLACE | (_WITHIN_A_BONE if named else set())
    return [w for w in words if w not in fine]
