"""Use explicit bilingual command attributes to disambiguate learned RGB regions."""
from __future__ import annotations

import re
import unicodedata

import numpy as np

PICK = {
    "colour": {"red": "đỏ", "orange": "cam", "yellow": "vàng", "green": "xanh lá",
               "blue": "xanh dương", "purple": "tím", "natural wood": "gỗ mộc"},
    "shape": {"half cylinder": "khối bán trụ", "triangular prism": "khối lăng trụ tam giác",
              "cylinder": "khối trụ", "cube": "khối lập phương", "cuboid": "khối hộp chữ nhật"},
    "size": {"small": "nhỏ", "large": "lớn"},
}
PLACE = {
    "colour": {"grey": "xám", "white": "trắng", "brown": "nâu", "black": "đen"},
    "outline": {"rectangle": "chữ nhật", "square": "vuông", "round": "tròn"},
    "depth": {"deep": "sâu", "shallow": "nông"},
    "position": {"left": "trái", "middle": "giữa", "right": "phải"},
}
ALIASES = {"rectangle": ("rectangular",), "grey": ("gray",),
           "half cylinder": ("half-cylinder", "bán trụ"),
           "triangular prism": ("lăng trụ tam giác",), "natural wood": ("natural",)}
INTRODUCER = re.compile(r"\b(?:into|inside|in|to|onto|vào|trong|sang)\b")
TRAY_NOUN = re.compile(r"\b(?:tray|bin|container|khay|thùng)\b")


def matches(words, value):
    return re.search(rf"\b{re.escape(value)}\b", words) is not None


def descriptors(task):
    task = " ".join(unicodedata.normalize("NFC", task).casefold().split())
    # Anchor at the final tray noun so position qualifiers after it do not
    # discard a colour or shape given earlier in the destination phrase.
    trays = list(TRAY_NOUN.finditer(task))
    before_tray = task[:trays[-1].start()] if trays else task
    split = list(INTRODUCER.finditer(before_tray))
    if not split:
        return {}, {}
    boundary = split[-1]
    left, right = task[:boundary.start()], task[boundary.end():]
    return match_attributes(left, PICK), match_attributes(right, PLACE)


def match_attributes(words, table):
    detected = {}
    for attribute, variants in table.items():
        remaining = words
        values = []
        for value in sorted(variants, key=len, reverse=True):
            phrases = [value, variants[value], *ALIASES.get(value, ())]
            if any(matches(remaining, phrase) for phrase in phrases):
                values.append("natural" if value == "natural wood" else value)
                for phrase in phrases:
                    remaining = re.sub(rf"\b{re.escape(phrase)}\b", " ", remaining)
        if len(values) == 1:
            detected[attribute] = values[0]
    return detected


def attribute_probabilities(stage, regions, visual, attribute, value):
    learned = visual.get(attribute, [{} for _ in regions])
    probs = np.array([p.get(value, 0.0) for p in learned], dtype=float)
    if stage == "place" and attribute in ("outline", "depth"):
        template = np.array([region.get("visual_" + attribute) == value for region in regions])
        if template.any():
            return 0.12 * probs + 0.88 * template
    if stage == "place" and attribute == "position" and len(regions) in (2, 3):
        centre_x = np.array([region["xy_m"][0] for region in regions])
        if value == "middle":
            return (abs(centre_x) < 0.025).astype(float)
        return (centre_x < -0.025 if value == "left" else centre_x > 0.025).astype(float)
    return probs


def rerank(task, stage, regions, visual, scores, *, include_pick=False):
    pick, place = descriptors(task)
    explicit = pick if stage == "pick" and include_pick else place if stage == "place" else {}
    if len(regions) < 2 or not explicit:
        return scores
    adjusted = np.asarray(scores, dtype=float).copy()
    for attribute, value in explicit.items():
        probs = attribute_probabilities(stage, regions, visual, attribute, value)
        if probs.max() >= 0.48 and np.ptp(probs) >= 0.22:
            strength = 2.0 if stage == "place" else 0.85
            adjusted += strength * np.log(0.16 + 0.84 * probs)
    return adjusted
