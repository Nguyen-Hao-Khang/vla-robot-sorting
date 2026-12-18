"""Validate the supported bilingual tabletop instructions and expose rejection reasons."""
import re
import unicodedata

from formal_grounding import descriptors, INTRODUCER, TRAY_NOUN, PICK, PLACE, ALIASES, matches

GROUP = re.compile(r'\b(?:all|every|both|c\u1ea3 hai|t\u1ea5t c\u1ea3|to\xe0n b\u1ed9|c\xe1c|m\u1ecdi)\b', re.IGNORECASE)
VERB = re.compile(r'\b(?:pick|lift|transfer|bring|shift|collect|gather|set|drop|d\u1ecdn|k\u1eb9p|cho|th\u1ea3|put|place|move|sort|grab|take|leave|deposit|g\u1eafp|nh\u1ea5c|l\u1ea5y|\u0111\u1eb7t|b\u1ecf|chuy\u1ec3n|ph\xe2n lo\u1ea1i)\b', re.IGNORECASE)
UNSUPPORTED = re.compile(r"\b(?:not|don.t|never|except|without|instead|or|then|kh\xf4ng|\u0111\u1eebng|ngo\u1ea1i tr\u1eeb|tr\u1eeb|ho\u1eb7c|sau \u0111\xf3|r\u1ed3i ti\u1ebfp t\u1ee5c)\b", re.IGNORECASE)
# Small, explicit corrections. Similar spellings of different colours are never guessed.
TYPOS = {'grye': 'grey', 'yelow': 'yellow', 'cylidner': 'cylinder', 'obect': 'object',
         'center': 'middle', 'centre': 'middle', 'khya': 'khay', 'ph\xe3i': 'ph\u1ea3i', 'l\u1eadpp': 'l\u1eadp'}
TYPO_PATTERN = re.compile(r'\b(?:' + '|'.join(TYPOS) + r')\b', re.IGNORECASE)
SHAPE_PLURAL = re.compile(r'\b(cylinder|prism|cube|cuboid)s\b', re.IGNORECASE)


def normalized_references(task):
    task = re.sub(r'\bv\u1ec1(?=\s+(?:khay|th\xf9ng)\b)', 'v\xe0o', task, flags=re.IGNORECASE)
    task = re.sub(r'\bg\u1ed7 t\u1ef1 nhi\xean\b', 'natural wood', task, flags=re.IGNORECASE)
    task = re.sub(r'\bkh\u1ed1i ch\u1eef nh\u1eadt\b', 'kh\u1ed1i h\u1ed9p ch\u1eef nh\u1eadt', task, flags=re.IGNORECASE)
    return SHAPE_PLURAL.sub(r'\1', task)


def requested_attributes(task):
    return descriptors(normalized_references(task))


def split_references(task):
    task = normalized_references(task).casefold()
    trays = list(TRAY_NOUN.finditer(task))
    if len(trays) != 1:
        return None
    separators = list(INTRODUCER.finditer(task[:trays[0].start()]))
    if not separators:
        return None
    return task[:separators[-1].start()], task[separators[-1].end():]


def conflicting_attributes(segments):
    for words, table in zip(segments, (PICK, PLACE), strict=True):
        for variants in table.values():
            remaining = words
            found = 0
            for value in sorted(variants, key=len, reverse=True):
                phrases = (value, variants[value], *ALIASES.get(value, ()))
                if any(matches(remaining, phrase) for phrase in phrases):
                    found += 1
                    for phrase in phrases:
                        remaining = re.sub(rf'\b{re.escape(phrase)}\b', ' ', remaining)
            if found > 1:
                return True
    return False


def pick_side(task):
    segments = split_references(task)
    if not segments:
        return None
    source = segments[0]
    left = re.search(r'\b(?:left(?:most)?|b\xean tr\xe1i)\b', source)
    right = re.search(r'\b(?:right(?:most)?|b\xean ph\u1ea3i)\b', source)
    if left and right:
        return 'conflict'
    return 'left' if left else 'right' if right else None


def check(text, group=False):
    task = ' '.join(unicodedata.normalize('NFC', text).split())
    task = TYPO_PATTERN.sub(lambda hit: TYPOS[hit.group().casefold()], task)
    group = group or bool(GROUP.search(task))
    if not 4 <= len(task) <= 240 or not VERB.search(task) or UNSUPPORTED.search(task):
        return task, group, 'invalid-command'
    pick, place = requested_attributes(task)
    segments = split_references(task)
    if not pick or not place or not segments or conflicting_attributes(segments):
        return task, group, 'invalid-command'
    return task, group, None
