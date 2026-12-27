"""Correct names that the model misspells, using the spelling in the question."""

import re
from difflib import SequenceMatcher

WORD = re.compile(r"(?<![\\A-Za-z])[A-Za-z]+")
# A capital letter in the middle of a sentence, as in "gives 18 to Mim"
MID_SENTENCE = re.compile(r"(?<=[a-z,] )[A-Z][a-z]+\b")
# Ordinary words that can look like names, or start a sentence
COMMON = set(
    "a i an as at be by do go he if in is it me my no of on or so to up us we am "
    "all and any are but can did for get had has her him his how its let may new not now off one "
    "old our out own per put see she six ten the too two use via was who why yes you sum add day "
    "what when where which while whom whose then there these they this that thus those their them "
    "find solve show step steps each every given calculate total final first second third since "
    "from form with will would have hence here also after before both some same such than time times "
    "rate marks mark lets start state part parts point price cost costs change original does more "
    "less many much alternative answer solution perspective problem verify verification therefore "
    "three four five seven eight nine train shop book books pens left give gives take next number "
    "jan feb mar apr jun jul aug sep oct nov dec mon tue wed thu fri sat sun "
    "january february march april june july august september october november december "
    "monday tuesday wednesday thursday friday saturday sunday".split()
)
# A currency word is only corrected straight after a number
AFTER_NUMBER = re.compile(r"(\d(?:\\[,;: ]|[\s$~])*(?:\\(?:text|mathrm)\s*\{\s*)?)(t[a-z]{1,4})\b")
# Places in a question where a word is almost always a person
ACTIONS = (
    "has|had|buys|bought|gives|gave|gets|got|saves|saved|earns|earned|sells|sold|scores|scored|"
    "spends|spent|pays|paid|walks|walked|reads|eats|ate|borrows|borrowed|lends|lent"
)
PERSON_PLACES = [
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"(?:^|[.?!]\s+)([a-z]+)\s+(?:{ACTIONS})\b",
        r"(?:^|[.?!]\s+)([a-z]+)\s+(?:is|was)\s+(?:\d+\s+years|older|younger|twice)\b",
        r"\bhow old (?:is|was)\s+([a-z]+)",
        r"\b(?:older|younger|taller|shorter)\s+than\s+([a-z]+)",
        r"\bdoes\s+([a-z]+)\s+(?:have|get|need|give|pay|earn|save|buy|spend|owe)\b",
    )
]
RECEIVES = re.compile(r"\b(?:gives|gave|gives? \d+(?: [a-z]+)? to|gave \d+(?: [a-z]+)? to)\s+([a-z]+)", re.IGNORECASE)
ENDINGS = ("s", "es", "d", "ed", "ing", "ly", "er")


def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def same_root(a: str, b: str) -> bool:
    """True for pairs such as cost and costs, which are not misspellings."""
    short, long = sorted((a.lower(), b.lower()), key=len)
    return any(long == short + end for end in ENDINGS)


def closest(word: str, names: set[str], lowest: float) -> str | None:
    """Return the most similar name, or nothing when two names are equally close."""
    ranked = sorted(((similar(word, name), name) for name in names), reverse=True)
    if not ranked or ranked[0][0] < lowest:
        return None
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None
    return ranked[0][1]


def name_corrections(response: str, question: str) -> dict[str, str]:
    """Compare the whole response with the question and return wrong word -> name."""
    asked = set(WORD.findall(question))
    known = {w.lower() for w in asked}
    written = set(WORD.findall(response))
    lower = {w for w in written if w.islower()}
    # A word that also appears in lower case is an ordinary word, not a name
    new = {w for w in written if w.istitle() and w.lower() not in known | lower | COMMON}
    name_like = new & set(MID_SENTENCE.findall(response))
    names = {w for w in asked if w.istitle() and w.lower() not in COMMON and len(w) > 1}
    fixes = {}

    # Names typed without a capital letter: accept one only if the model treats it as a name
    typed_lower = {w for w in asked if w.islower() and len(w) > 2 and w not in COMMON}
    for word in set(MID_SENTENCE.findall(response)):
        if word.lower() in typed_lower - lower:
            names.add(word)
    for word in name_like:
        name = closest(word, typed_lower | names, 0.75)
        if name in typed_lower and not same_root(word, name):
            if word[0].lower() == name[0] or len(name) == 3:
                names.add(name.title())
    receivers = {w for w in RECEIVES.findall(question) if w.lower() not in COMMON}
    people = {w for place in PERSON_PLACES for w in place.findall(question)} | receivers
    names |= {w.title() for w in people & typed_lower}
    for name in names:
        if name.lower() in typed_lower:
            fixes[name.lower()] = name

    for word in new:
        long_name = closest(word, {n for n in names if len(n) > 3 and n[0] == word[0]}, 0.75)
        short_name = closest(word, {n for n in names if len(n) <= 3}, 0.66) if word in name_like else None
        if long_name or short_name:
            fixes[word] = long_name or short_name

    # An unknown name after "to" or "gives" can only be the person who receives something
    for word in set(re.findall(r"\b(?:to|gives|gave) ([A-Z][a-z]+)\b", response)) & name_like:
        name = closest(word, {w.title() for w in receivers}, 0.5)
        if name:
            fixes.setdefault(word, name)

    # A lower-case misspelling, as in "gives 18 mangoes to sim"
    for word in lower - known - COMMON:
        name = closest(word, {w.title() for w in receivers}, 0.66)
        if name and len(re.findall(rf"\b(?:to|gives|gave) {word}\b", response)) == len(
            re.findall(rf"\b{word}\b", response)
        ):
            fixes[word] = name
            if word.title() in written - names:
                fixes[word.title()] = name

    # A name broken in two, such as "N usrat"; "A" and "I" are real words
    for first, rest in re.findall(r"\b([B-HJ-Zb-hj-z]) ([a-z]{3,})\b", response):
        name = closest(first + rest, {n for n in names if n[0] == first.upper()}, 0.85)
        if name:
            fixes[f"{first} {rest}"] = name
    if "taka" in known:
        for _, word in AFTER_NUMBER.findall(response):
            if word not in known | COMMON and similar("taka", word) >= 0.75:
                fixes[word] = "taka"
    return fixes


def fix_names(text: str, fixes: dict[str, str]) -> str:
    if not fixes:
        return text
    words = "|".join(re.escape(w) for w in sorted(fixes, key=len, reverse=True))
    return re.sub(rf"(?<![\\A-Za-z])(?:{words})(?![A-Za-z])", lambda m: fixes[m[0]], text)
