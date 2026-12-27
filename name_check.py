"""Correct names that the model misspells, using the spelling in the question."""

import re
from difflib import SequenceMatcher

WORD = re.compile(r"(?<![\\A-Za-z])[A-Za-z]+")
# Words that often start a sentence and are not names
COMMON = set(
    "what when where which while who whom whose why how the then there these they this that thus "
    "those their find solve show step steps each every given calculate total final first second "
    "third since from form with will would have hence here also after before both some same time "
    "times rate marks mark let lets start state sum part parts point price cost change original "
    "alternative answer solution perspective problem verify verification therefore if in is are "
    "one two three four five six seven eight nine ten shop train book books pens".split()
)
# A currency word is only corrected straight after a number
AFTER_NUMBER = re.compile(r"(\d(?:\\[,;: ]|[\s$~])*(?:\\(?:text|mathrm)\s*\{\s*)?)(t[a-z]{1,4})\b")


def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def names_in(question: str) -> list[str]:
    return sorted(
        {w for w in WORD.findall(question) if len(w) >= 4 and w.istitle() and w.lower() not in COMMON}
    )


def fix_names(text: str, question: str) -> str:
    names = names_in(question)
    known = {w.lower() for w in WORD.findall(question)}
    # A word that also appears in lower case is an ordinary word, not a name
    ordinary = {w for w in WORD.findall(text) if w.islower()} | COMMON

    def fix_word(match: re.Match) -> str:
        word = match[0]
        if not word.istitle() or word.lower() in known or word.lower() in ordinary:
            return word
        best = max(names, key=lambda name: similar(name, word))
        close = best[0] == word[0] and similar(best, word) >= 0.75
        return best if close else word

    def fix_taka(match: re.Match) -> str:
        word = match[2]
        wrong = word not in known and word not in COMMON and similar("taka", word) >= 0.75
        return match[1] + "taka" if wrong else match[0]

    def join_split(match: re.Match) -> str:
        joined = match[1] + match[2]
        best = max(names, key=lambda name: similar(name, joined))
        return best if best[0] == match[1] and similar(best, joined) >= 0.85 else match[0]

    if names:
        # a name broken in two, such as "N usrat"; "A" and "I" are real words
        text = re.sub(r"\b([B-HJ-Z]) ([a-z]{3,})\b", join_split, text)
        text = WORD.sub(fix_word, text)
    if "taka" in known:
        text = AFTER_NUMBER.sub(fix_taka, text)
    return text
