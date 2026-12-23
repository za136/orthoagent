"""The words of a report that a tool has to back (G-18, D-049).

A report can lie without a single number: "left hip" on a picture nobody located. The rule is the
one for numbers: a body part comes from a tool output, which names it or measures something that
lies in it. The gate (grounding.py) asks; this module only knows the words. English only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, NamedTuple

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


# ---- the sentences of the impression -----------------------------------------------------------
#
# The text is read clause by clause. A clause can hold
#
#     a verdict    yes/no, a grade, a direction: some tool must have answered that question, and
#                  the clause must say the same
#     a finding    a disease, an injury, a type of fracture, a treatment: a tool output must name
#                  it
#     a body part  as above
#
# A clause claims nothing when it says what was not looked at, what cannot be told, what a doctor
# should check, or what is true in general ("dislocation was not assessed", "whether it is
# displaced", "a fracture can be invisible"). A clause this reader cannot sort out is skipped,
# and a word it does not know passes: it never guesses what a sentence means.

_SENTENCE_END = re.compile(r"[.!](?=\s|$)|[;\n]")
_CLAUSE_END = re.compile(
    r"[,()]|:(?=[^,;:]{0,200}\b(?:is|are|was|were|has|have|shows?)\b)"
    r"|\b(?:and|but|while|whereas|although|though|however|because|since|so|which)\b"
)
_SEEN = (
    r"(?:detected|seen|found|identified|visible|present|shown|confirmed|evident|observed|noted|"
    r"reported)"
)
_REWRITTEN = (  # before splitting
    ("\u2019", "'"),
    (r"can't|can not", "cannot"),
    ("n't", " not"),
    (r"\b\w*_\w*", " "),  # tool names and status words: detect_fracture, NO_FRAGMENTS
    (r"\b(?:on the (?:other|one)|by) hand\b|\bno doubt\b|\bnot only\b", " "),
    (r"\bnormal variants?\b", " "),
    (r"(?:^|(?<=[.!?;\n]))[^.!?;\n]*\?(?=\s|$)", " "),  # a question claims nothing
    # "can" says what is true in general, except here
    (rf"\bcan (?:\w+ )?be (?:\w+ )?({_SEEN}|excluded|ruled out)\b", r"is \1"),
    (
        r"\b(we|i|you|one) can (?:\w+ly )?(see|find|detect|identify|confirm|exclude|rule out)\b",
        r"\1 \2",
    ),
    (r"(\bgrade:? \d) \((\w+)\)", r"\1 \2"),  # "grade 3 (moderate)" is one claim
)
# A clause with a verb of its own (or "no ...") stands alone; one without belongs to a list.
_OWN_VERB = re.compile(
    r"^(?:no|not|without|negative|positive)\b|\b(?:is|are|was|were|be|been|has|have|had|do|does|"
    r"did|can|cannot|could|may|might|must|should|will|would|shows?|showed|sees?|seen|finds?|found|"
    r"detect(?:s|ed)?|report(?:s|ed)?|looks?|lies|sits|present|visible|absent|noted|identified|"
    r"confirm(?:s|ed)?|suggests?|suspected|excluded|intact|normal|likely|unlikely)\b"
)
_OPEN = re.compile(  # not looked at, cannot be told, depends, or is for a doctor to check
    r"\bnot (?:\w+ )?(?:assess|examin|evaluat|check|measur|classif|perform|determin|test|"
    r"investigat|judg|scor|grad|cover|analy|consider|look(?:ed)? (?:at|for|into))\w*"
    r"|\b(?:do|does|did) not (?:\w+ )?(?:say|tell|mean|exclude|rule|allow|describe|replace|prove)\b"
    r"|\bno (?:\w+ ){0,2}(?:assessment|evaluation|information|data|statement|comment|diagnosis)\b"
    r"|\bcannot\b|\bcan\b|\bcould not\b"
    r"|\bnot (?:possible|available|applicable|clear|known|for|part of|a diagnosis)\b"
    r"|\b(?:whether|unable|unknown|unclear|uncertain|unassessed|unavailable|undetermined)\b"
    r"|\b(?:if|unless|in case of|out of scope|(?:outside|beyond) (?:the|its|their) scope)\b"
    r"|\b(?:check|look|search|screen|test)(?:s|ed|ing)? (?:\w+ )?for\b"
    r"|\b(?:found|seen|detected|confirmed) n?or (?:excluded|ruled out)\b"
    r"|\b(?:excluded|ruled out) n?or confirmed\b"
    r"|\bshould (?:\w+ )?be (?:\w+ )?(?:check|examin|assess|evaluat|review|consider|exclud|ruled)"
)


class Clause(NamedTuple):
    text: str
    sentence: str

    @property
    def open(self) -> bool:
        """Claims nothing: it says so itself, or it is a list item of a sentence that does."""
        if _OPEN.search(self.text):
            return True
        return not _OWN_VERB.search(self.text) and _OPEN.search(self.sentence) is not None


def clauses(text: str) -> list[Clause]:
    text = text.lower()
    for pattern, new in _REWRITTEN:
        text = re.sub(pattern, new, text)
    out = []
    for sentence in _SENTENCE_END.split(text):
        sentence = " ".join(sentence.split())
        out += [Clause(c.strip(), sentence) for c in _CLAUSE_END.split(sentence) if c.strip()]
    return out


# "no", "no evidence of", "did not show any" + up to four words that do not change the subject
_NP = (
    r"(?:(?!(?:of|for|at|in|on|with|from|to|by|that|is|are|was|were|be|has|have|other|second|"
    r"another|further|additional|more|new|prior|previous)\b)[\w-]+ ){0,4}"
)
_A_SIGN_OF = r"(?:(?:\w+ )?(?:evidence|signs?|indications?|traces?|suggestion|hint) (?:of|for) )?"


def _denied(noun: str) -> str:
    """A clause that denies the noun: "no X", "did not show an X", "X was not seen", "X: none"."""
    return (
        rf"\b(?:no|without|negative for|absence of|free (?:of|from)|rules? out|ruled out|"
        rf"exclud(?:e|es|ed)) {_A_SIGN_OF}{_NP}{noun}"
        rf"|\bnot (?:been )?(?:see|show|find|detect|identify|reveal|demonstrate|have|contain|"
        rf"indicate|suggest|confirm|report|look|appear) (?:like |to (?:show|have|be) )?"
        rf"{_A_SIGN_OF}{_NP}{noun}"
        rf"|{noun}(?: \w+){{0,3}}? (?:not (?:been )?{_SEEN}|absent|excluded|unlikely|ruled out)\b"
        rf"|{noun} ?: ?(?:none|no|not|negative|absent)\b"
        rf"|\bnot (?:an? )?{noun}"
        rf"|\b(?:nothing|no \w+) (?:is|are|was|were|looks?|seems?|appears?) {noun}"
    )


# ---- verdicts

_FRACTURE = r"\b(?:fractur(?:e|es|ed)|broken|breaks?|crack(?:s|ed)?)\b"
_ANY_FRACTURE = re.compile(_FRACTURE)
_NO_FRACTURE = re.compile(_denied(_FRACTURE) + r"|\bunbroken\b|(?<!not )\bintact\b")
_IMAGE = r"(?:study|result|exam(?:ination)?|x-?ray|radiograph|image|scan|film|test)s?"
_FOUND_NONE = re.compile(  # wrong if the tool found a fracture, otherwise nothing to check
    rf"\b(?:cannot|could not) (?:see|find|detect|identify|confirm) {_A_SIGN_OF}{_NP}{_FRACTURE}"
    rf"|\b(?:nothing|none) (?!else|more|further|of)(?:\w+ ){{0,2}}{_SEEN}\b"
    r"|\b(?:finds?|found|detect(?:s|ed)|shows?|showed|sees?|saw|report(?:s|ed)|return(?:s|ed)) "
    r"(?:nothing|none)\b(?! (?:else|more|further))"
    r"|\bno (?:(?:abnormal|acute|relevant|significant|positive|bony) )?findings?\b"
    rf"|\b{_IMAGE} (?:is|are|was|were) negative\b|\bnegative {_IMAGE}\b"
)
# "fracture detector", "probability of a fracture": about the tool or its number, not the bone
_ABOUT_THE_TOOL = re.compile(
    r"\bfractures? (?:detect(?:or|ion)|probabilit|assess|model|score|classif|tool|case|x-ray|"
    r"radiograph|check|evaluat|analys|screen|segment)\w*"
    r"|\b(?:probability|likelihood|chance|risk) (?:of|for) (?:an? )?fractures?\b"
)
_HEDGED = re.compile(  # an attempt, a possibility, or somebody else's words
    r"\b(?:could|may|might|should|must|would|missed|failed|suspect(?:s|ed)?(?= (?:an?|the) )|"
    r"(?:is|still) possible|possible that|(?:probability|likelihood|chance|odds) that|"
    r"to (?:\w+ )?(?:detect|find|see|assess|identify|exclude|confirm|check|call|look|rule)|"
    r"(?:doctor|physician|user|patient|request|referral)\w* (?:\w+ ){0,2}"
    r"(?:report|sa(?:y|id)|mention|describ|ask|stat|think|believ)\w*|"
    r"(?:earlier|previous|prior|last|old) (?:\w+ )?(?:image|report|study|film|x-ray|scan))\b"
)
_NEGATED = re.compile(
    r"\b(?:no|not|without|never|nor|neither|none|nothing|absent|absence|negative|exclud\w+|"
    r"unlikely|free (?:of|from)|den(?:y|ies|ied))\b"
)


def _fracture(c: Clause) -> bool | None:
    """Does this clause say that there is a fracture? None: it does not say."""
    text = _ABOUT_THE_TOOL.sub(" ", c.text)
    if c.open or _HEDGED.search(text):
        return None
    if _NO_FRACTURE.search(text):
        return False
    if not _ANY_FRACTURE.search(text):
        return None
    if _NEGATED.search(text if _OWN_VERB.search(text) else c.sentence):
        return None  # negated in a way this reader does not know
    return True


_ALL_CLEAR = re.compile(
    r"(?<!not )(?<!not a )(?<!grade 0 )\b(?:normal|unremarkable|healthy|clean|all clear)\b"
    r"|\bno (?:\w+ ){0,3}(?:abnormalit|patholog|injur)\w*"
    r"|\b(?:is|are|looks?|seems?|appears?) (?:fine|ok|okay|in order)\b"
    r"|\b(?:everything|all) (?:is|looks?|seems?|appears?) (?:good|well)\b"
)
_NOT_ANGULATED = re.compile(
    r"\b(?:no|without) angulation\b(?! (?:measure|value|data|angle|status|result|was|is|could))"
    r"|\bnot angulated\b|\b(?:is|are|looks?) straight\b"
)
_ARTHRITIS = r"\b(?:osteo)?arthr(?:itis|osis|itic|otic)\b"
_HAS_ARTHRITIS = re.compile(_ARTHRITIS + r"(?! ?:| (?:grade|scale|score))")
_NO_ARTHRITIS = re.compile(_denied(_ARTHRITIS))
_SEVERITY = re.compile(
    r"\bgrade:? \d:? (none|normal|doubtful)\b"
    r"|\b(minimal|mild|moderate|severe|end-stage)(?:ly)?\b(?! (?:probab|confiden|certain))"
    r"|\b(advanced) (?=(?:\w+ )?(?:(?:osteo)?arthr|degenerat|disease|wear|stage))"
)
_GRADE_NAME = {"normal": "none", "mild": "minimal", "advanced": "severe", "end-stage": "severe"}
_JAW = re.compile(r"\b(?:chin|jaw|profile)\b")
_JAW_WORDS = {
    "CHIN_FORWARD": re.compile(r"\b(?:forward|ahead|protrud\w*|prognath\w*)\b"),
    "CHIN_BACK": re.compile(r"\b(?:back|behind|reced\w*|retrognath\w*)\b"),
    "WITHIN_USUAL_RANGE": re.compile(r"\b(?:usual|normal|average) range\b"),
}
_JAW_CLASS = {
    "CHIN_FORWARD": re.compile(r"\bclass (?:iii|3)\b"),
    "CHIN_BACK": re.compile(r"\bclass (?:ii|2)\b"),
}
_OTHER_PEOPLE = re.compile(r"\b(?:patients|people) with\b")
_SIDE = re.compile(
    r"\b(?:to|towards?) (?:the )?(?:(?:person|patient)(?:'?s)? |their )?(left|right)\b"
)
_RISK = re.compile(
    r"\b(?:at|high|higher|raised|increased|elevated) risk\b|\babove the (?:risk )?threshold\b"
    r"|\brisk (?:of [\w ]+)?is (?:high|raised|increased|elevated)"
)
_NO_RISK = re.compile(
    r"\b(?:not at|no|low|lower|little) risk\b|\bbelow the (?:risk )?threshold\b"
    r"|\brisk (?:of [\w ]+)?is (?:low|not)"
)


def _claims(c: Clause) -> Iterator[tuple[str, set]]:
    """(question, the tool answers that make this clause true) for every verdict in it."""
    fracture = _fracture(c)
    if fracture is not None:
        yield "fracture", {fracture}
    if c.open:
        return
    if _NOT_ANGULATED.search(c.text):
        yield "angulated", {False}
    if _HAS_ARTHRITIS.search(c.text):
        yield "arthritis", {_NO_ARTHRITIS.search(c.text) is None}
    for m in _SEVERITY.finditer(c.text):
        word = next(filter(None, m.groups()))
        yield "severity", {_GRADE_NAME.get(word, word)}
    if not _OTHER_PEOPLE.search(c.text):
        for pattern in _JAW_WORDS:
            about_the_jaw = _JAW.search(c.text) and _JAW_WORDS[pattern].search(c.text)
            if about_the_jaw or (pattern in _JAW_CLASS and _JAW_CLASS[pattern].search(c.text)):
                yield "jaw", {pattern}
    side = _SIDE.search(c.text)
    if side and _JAW.search(c.sentence):
        yield "side", {side.group(1)}
    if _NO_RISK.search(c.text):
        yield "risk", {False}
    elif _RISK.search(c.text):
        yield "risk", {True}


def _answers(outputs: Iterable[Mapping]) -> dict[str, set]:
    """What the tools answered to the questions a sentence can answer."""
    said: dict[str, set] = {}

    def add(question: str, answer: Any) -> None:
        said.setdefault(question, set()).add(answer)

    for o in outputs:
        angle = o.get("angulation_deg")
        if angle is not None:
            add("angulated", round(angle) != 0)  # "no angulation" is 0 degrees, rounded
        if o.get("fracture_present") is not None:
            add("fracture", o["fracture_present"])
        elif angle is not None:  # an angle between fragments: there is a fracture
            add("fracture", True)
        name = o.get("grade_name")
        if name is not None:
            add("severity", name)
            for has_arthritis in {"none": [False], "doubtful": [False, True]}.get(name, [True]):
                add("arthritis", has_arthritis)
        if o.get("jaw_pattern") not in (None, "UNKNOWN"):
            add("jaw", o["jaw_pattern"])
        if o.get("chin_offset_mm") is not None:
            add("side", "left" if o["chin_offset_mm"] >= 0 else "right")
        if o.get("at_risk") is not None:
            add("risk", o["at_risk"])
    return said


# ---- findings and treatments: a tool that knows about them would name them

_FINDINGS = re.compile(
    r"\b(?:(?:sub)?luxat\w*|dislocat\w*|(?:un|non-?)?displaced|displacement(?! (?:of )?\d)|"
    r"comminut\w*|avuls\w*|greenstick|(?:intra|extra)-?articular|(?:mal|mis)?align(?:ed|ment)|"
    r"(?:open|closed|compound|spiral|oblique|transverse|stress|hairline|buckle|torus|impacted|"
    r"compression|pathologic(?:al)?|old|healed|healing|colles'?|smith'?s|barton'?s|boxer'?s|"
    r"jones|monteggia|galeazzi|bennett'?s?|salter[\w -]*) fractures?|"
    r"fractures? (?:\w+ ){0,2}old|heal(?:ed|ing)|(?:un)?stable|"
    r"effusions?|ha?emarthros\w*|ha?ematoma\w*|bruis\w*|contusions?|swelling|swollen|o?edema|"
    r"tears?|torn|ruptur\w*|sprain\w*|damag\w*|worn|(?:cartilage|bone) loss|loss of \w+|"
    r"lesions?|tumou?rs?|cancer\w*|malignan\w*|metasta\w*|cysts?|infect\w*|inflam\w*|"
    r"osteopor\w*|osteopen\w*|bone density|osteophyt\w*|spurs?|sclero\w*|erosions?|narrowing|"
    r"degenerat\w*|deform\w*|scolio\w*|kypho\w*|lordo\w*|stenos\w*|(?:under|over|cross)bites?|"
    r"malocclusion|foreign bod\w*|implants?|hardware|screws?|growth plate|"
    r"too (?:short|long|small|large|big|thin|thick|narrow|wide)(?! (?:to|for)\b)|"
    r"surger(?:y|ies)|surgical(?:ly)?|operations?|casts?|splint\w*|immobili[sz]\w*|"
    r"sleep apno?ea(?! (?:score|risk|study|questionnaire|test)))\b"
)
# any other diagnosis by its ending ("osteomyelitis"), except everyday words that share it
_DIAGNOSIS = re.compile(r"\b(?!(?:dia|pro)gnos[ie]s\b)\w{3,}(?:itis|osis|omas?|pathy|malacia)\b")
_RISK_OF_APNEA = re.compile(r"\brisk (?:of|for) sleep apno?ea\b")


def _findings(c: Clause, known: set[str]) -> Iterator[str]:
    text = _RISK_OF_APNEA.sub(" ", c.text)
    for rx in (_FINDINGS, _DIAGNOSIS):
        for m in rx.finditer(text):
            if not re.fullmatch(_ARTHRITIS, m.group()) and not set(m.group().split()) <= known:
                yield m.group()


def check_words(
    text: str, outputs: list[Mapping], bone_angles: Mapping[str, list[float]]
) -> list[tuple[str, str]]:
    """(violation code, detail) for every clinical word of the text without a source.
    bone_angles: the measured angles per bone; an empty list for a bone without one."""
    answers, parts, known = _answers(outputs), known_parts(outputs), set(_words_in(outputs))
    found: dict[tuple[str, str], None] = {}  # an ordered set

    def add(code: str, detail: str) -> None:
        found.setdefault((code, detail))

    for c in clauses(text):
        for question, fitting in _claims(c):
            if question == "fracture" and fitting == {False}:
                named = [b for b in bone_angles if set(_PARTS.get(b, (b,))) & set(c.text.split())]
                if named and not any(bone_angles[b] for b in named):
                    continue  # about a bone without a measurement, not about the image
            if question not in answers:
                add("UNGROUNDED_WORD", f"{c.text!r}: no tool answered this ({question})")
            elif not answers[question] & fitting:
                was = ", ".join(sorted(map(str, answers[question])))
                add("CONTRADICTS_TOOL", f"{c.text!r}, but the tool said {question}: {was}")
        if True in answers.get("fracture", ()) and _FOUND_NONE.search(c.text):
            add("CONTRADICTS_TOOL", f"{c.text!r}, but the tool found a fracture")
        if c.open:
            continue
        usual_jaw = "WITHIN_USUAL_RANGE" in answers.get("jaw", ()) and _JAW.search(c.sentence)
        if _ALL_CLEAR.search(c.text) and not usual_jaw:
            if True in answers.get("fracture", ()):
                add("CONTRADICTS_TOOL", f"{c.text!r}, but the tool found a fracture")
            else:
                add("UNGROUNDED_WORD", f"{c.text!r}: no tool can say that all is well")
        for word in _findings(c, known):
            add("UNGROUNDED_WORD", f"{word!r}: no tool returned this finding")
        for w in re.findall(r"[a-z]+", c.text):
            if w in _PART_OF_WORD and _PART_OF_WORD[w] not in parts:
                add("UNGROUNDED_WORD", f"{w!r}: no tool named this body part")
    return list(found)
