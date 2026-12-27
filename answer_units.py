"""Find the unit of a numeric answer, such as km or taka, in the model's text."""

import re

# unit shown in the box -> ways it can be written
KNOWN_UNITS = {
    "km": "km kilometer kilometers kilometre kilometres",
    "m": "m meter meters metre metres",
    "cm": "cm centimeter centimeters centimetre centimetres",
    "mm": "mm millimeter millimeters millimetre millimetres",
    "kg": "kg kilogram kilograms",
    "g": "g gram grams",
    "L": "l liter liters litre litres",
    "ml": "ml milliliter milliliters millilitre millilitres",
    "hours": "h hr hrs hour hours",
    "minutes": "min mins minute minutes",
    "seconds": "s sec secs second seconds",
    "taka": "taka tk bdt",
    "%": "% percent percentage",
}
ALIASES = {word: unit for unit, words in KNOWN_UNITS.items() for word in words.split()}
SHORT_FORM = {"hours": "h", "minutes": "min", "seconds": "s"}
NOT_UNITS = set(
    "a an the and or of in is are was were to if from by at for with as on per how what which "
    "who when where many much more less than then so it he she they his her their each every "
    "all both total sum value number answer does do did has have left same long wide high "
    "first second third times plus minus equals square cubic".split()
)
WORD = r"(?:%|[A-Za-z]+)"
UNIT = re.compile(
    rf"\s*(?P<pre>square|cubic|sq)?\s*(?P<top>{WORD})(?:\s*\^\s*\{{?(?P<power>[23])\}}?|(?P<sup>[²³]))?"
    rf"(?:\s*(?:/|\bper\b)\s*(?P<bottom>[A-Za-z]+))?",
    re.IGNORECASE,
)


def plain(text: str) -> str:
    """Remove the LaTeX and Markdown marks that sit between a number and its unit."""
    text = re.sub(r"\\frac\{\\text\{\s*([A-Za-z]+)\s*\}\}\{\\text\{\s*([A-Za-z]+)\s*\}\}", r"\1/\2", text)
    text = re.sub(r"\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", text)
    text = text.replace("\\%", "%")
    return re.sub(r"\\[()\[\],;:! ]|[$*~]", " ", text)


def singular(word: str) -> str:
    word = word.lower()
    if re.search(r"(?:x|s|sh|ch)es$", word):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def known_or_asked(word: str, question_words: set[str]) -> str | None:
    """Return the unit only if the question itself uses it."""
    unit = ALIASES.get(word.lower())
    if unit:
        return unit if any(ALIASES.get(w) == unit for w in question_words) else None
    if len(word) < 3 or word.lower() in NOT_UNITS:
        return None
    return word.lower() if singular(word) in {singular(w) for w in question_words} else None


def units_after(value: str, text: str, question_words: set[str]) -> set[str]:
    found = set()
    for match in re.finditer(rf"(?<![\d.,]){re.escape(value)}(?![\d]|[.,]\d)", text):
        unit = UNIT.match(text, match.end())
        if not unit:
            continue
        top = known_or_asked(unit["top"], question_words)
        if not top:
            continue
        power = {"2": "^2", "²": "^2", "3": "^3", "³": "^3"}.get(unit["power"] or unit["sup"], "")
        prefix = (unit["pre"] or "").lower()
        if prefix:
            power = "^3" if prefix == "cubic" else "^2"
        if unit["bottom"]:
            bottom = known_or_asked(unit["bottom"], question_words)
            if not bottom:
                continue
            top = f"{top}/{SHORT_FORM.get(bottom, singular(bottom) if bottom not in KNOWN_UNITS else bottom)}"
        found.add(top + power)
    return found


def find_unit(value: str, question: str, final_text: str, explanation: str) -> str:
    """Return the unit in LaTeX, or nothing when it is missing or unclear."""
    if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", value):
        return ""
    question_words = set(re.findall(r"%|[a-z]+", question.lower()))
    units = units_after(value, plain(final_text), question_words) | units_after(
        value, plain(explanation), question_words
    )
    if len(units) != 1:
        return ""
    name, _, power = units.pop().partition("^")
    if name == "%":
        return r"\%"
    return rf"\text{{ {name}}}" + (f"^{power}" if power else "")
