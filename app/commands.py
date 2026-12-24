"""Turn spoken or typed Esper commands into actions the screen can run.

The vocabulary follows the scene in Blade Runner:
    "Enhance 224 to 176."  "Track 45 right."  "Stop."  "Pull back."
    "Wait a minute, go back."  "Give me a hard copy right there."

Coordinates are in screen-grid units: 0-1000 across the photo's width,
with the same unit size going down, so the numbers you read off the grid
are the numbers you say.

Speech-to-text writes numbers in many ways ("224", "two twenty-four",
"two hundred and twenty four", and sometimes turns "to" into "2"), so
the parser accepts all of them.
"""
from __future__ import annotations

import re
from typing import Any

UNITS = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1000}
NUMBER_WORDS = set(UNITS) | set(TEENS) | set(TENS) | set(SCALES)

# Words that join two coordinates: "224 to 176", "224 by 176", "224 and 176".
JOINERS = {"to", "too", "by", "and", "x", "dash", "slash", "comma"}

DIRECTIONS = {
    "right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1),
    "east": (1, 0), "west": (-1, 0), "north": (0, -1), "south": (0, 1),
}

# Common mishearings of the command words.
WORD_FIXES = {
    "enhanced": "enhance", "enhancing": "enhance", "enhances": "enhance",
    "inhance": "enhance", "inhanced": "enhance", "enhanse": "enhance",
    "in hands": "enhance", "and hands": "enhance", "enhance it": "enhance",
    "truck": "track", "tracked": "track", "tracking": "track", "trak": "track",
    "tract": "track", "trek": "track",
    "hardcopy": "hard copy", "hard-copy": "hard copy", "heart copy": "hard copy",
    "hard coffee": "hard copy",
    "centre": "center", "centered": "center", "centred": "center",
    "zoom in": "enhance", "zoom out": "pull back",
    "pullback": "pull back", "pull it back": "pull back", "back off": "pull back",
    "pull out": "pull back", "pulled back": "pull back",
}


def _normalise(text: str) -> str:
    t = text.lower()
    t = t.replace("’", "'")
    # "45-right" / "forty-five" / "224-176" -> separate tokens.
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", t)
    t = re.sub(r"(?<![\d,.])([1-9]),(?=\d{3}(?!\d))", r"\1", t)  # 1,000 -> 1000
    t = re.sub(r"(?<=\d)\s*[-/x×,:]\s*(?=\d)", " to ", t)
    for wrong, right in sorted(WORD_FIXES.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"\b{re.escape(wrong)}\b", right, t)
    t = re.sub(r"[^a-z0-9.\s]", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # keep decimal points only
    return re.sub(r"\s+", " ", t).strip()


def words_to_number(words: list[str]) -> float | None:
    """Convert a run of number words to a value.

    "two hundred twenty four" -> 224 (ordinary counting), while
    "two twenty four" / "one seventy six" / "one oh five" are read the way
    people say coordinates: digit groups strung together -> 224, 176, 105.
    """
    words = [w for w in words if w != "and"]
    if not words:
        return None
    if any(w in SCALES for w in words):
        total = current = 0
        for w in words:
            if w in UNITS:
                current += UNITS[w]
            elif w in TEENS:
                current += TEENS[w]
            elif w in TENS:
                current += TENS[w]
            elif w == "hundred":
                current = max(current, 1) * 100
            elif w == "thousand":
                total += max(current, 1) * 1000
                current = 0
            else:
                return None
        return float(total + current)

    groups: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in TENS:
            value = TENS[w]
            if i + 1 < len(words) and words[i + 1] in UNITS and UNITS[words[i + 1]] > 0 \
                    and words[i + 1] not in ("oh", "o"):
                value += UNITS[words[i + 1]]
                i += 1
            groups.append(str(value))
        elif w in TEENS:
            groups.append(str(TEENS[w]))
        elif w in UNITS:
            groups.append(str(UNITS[w]))
        else:
            return None
        i += 1
    return float("".join(groups))


def _tokens(text: str) -> list[Any]:
    """Split text into words, with numbers (digits or words) folded into floats."""
    out: list[Any] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            n = words_to_number(run)
            if n is not None:
                out.append(n)
            else:
                out.extend(run)
            run.clear()

    for w in text.split():
        if re.fullmatch(r"\d+(\.\d+)?", w):
            flush()
            out.append(float(w))
        elif w in NUMBER_WORDS and w != "o":
            run.append(w)
        elif w == "and" and run and run[-1] in SCALES:
            # "two hundred and twenty" keeps going; "thirty and forty" is two numbers.
            run.append(w)
        else:
            flush()
            out.append(w)
    flush()
    # Strip a trailing "and" that got swallowed into a number run.
    return out


def _numbers_with_joiners(tokens: list[Any]) -> list[float]:
    """Collect the numbers in a clause, treating a lone 2 between two numbers
    as the word "to" ("enhance 224 2 176")."""
    nums: list[float] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if isinstance(tok, float):
            prev_is_num = bool(nums) and i > 0 and isinstance(tokens[i - 1], float)
            next_is_num = i + 1 < len(tokens) and isinstance(tokens[i + 1], float)
            if tok == 2.0 and prev_is_num and next_is_num and len(nums) == 1:
                i += 1
                continue
            nums.append(tok)
        i += 1
    return nums


def _split_clauses(raw: str) -> list[str]:
    # Split on sentence punctuation and "then" before normalising removes them.
    parts = re.split(r"[.;!?]+|\bthen\b", raw, flags=re.I)
    return [p for p in (s.strip() for s in parts) if p]


def parse_clause(text: str) -> dict[str, Any] | None:
    t = _normalise(text)
    if not t:
        return None
    toks = _tokens(t)
    words = [w for w in toks if isinstance(w, str)]
    wset = set(words)
    joined = " " + " ".join(str(w) for w in toks) + " "
    nums = _numbers_with_joiners(toks)

    def has(*phrases: str) -> bool:
        return any(f" {p} " in joined for p in phrases)

    if has("stop", "hold it", "hold", "freeze", "halt", "wait"):
        if not has("wait a minute", "wait a second", "wait a sec"):
            return {"action": "stop"}
    if has("go back", "wait a minute", "wait a second", "wait a sec", "undo", "back up",
           "previous", "last one"):
        return {"action": "back"}
    if has("find face", "find the face", "find faces", "find a face", "look for a face", "any faces",
           "is there a face", "who is that", "who s that", "whos that"):
        return {"action": "find_face"}
    if has("mirror", "unwarp", "un warp", "flatten", "look through", "straighten the reflection",
           "reflection"):
        return {"action": "mirror"}
    if has("compare", "before and after", "before after"):
        return {"action": "compare", "on": None}          # toggle
    if has("original", "before", "show me the original", "unenhanced", "raw"):
        return {"action": "compare", "on": True}
    if has("after", "show ai", "back to ai", "ai version"):
        return {"action": "compare", "on": False}
    if has("hard copy", "print", "printout", "print out", "save it", "snapshot",
           "take a picture", "screenshot"):
        return {"action": "hardcopy"}
    if has("full frame", "reset", "start over", "whole picture", "whole image",
           "full picture", "all the way out", "show me everything"):
        return {"action": "reset"}
    if has("pull back", "back out", "wider", "widen"):
        steps = int(nums[0]) if nums and nums[0] <= 6 else 1
        return {"action": "pull_back", "steps": max(1, steps)}

    direction = next((DIRECTIONS[w] for w in words if w in DIRECTIONS), None)
    if "track" in wset or "pan" in wset or "move" in wset or "go" in wset or \
            "slide" in wset or "shift" in wset or (direction and not nums[1:]):
        if direction:
            amount = nums[0] if nums else None
            return {"action": "track", "dx": direction[0], "dy": direction[1], "amount": amount}
        if len(nums) >= 2 and ("go" in wset or "move" in wset):
            return {"action": "center", "x": nums[0], "y": nums[1]}

    if "enhance" in wset or "magnify" in wset or "closer" in wset or "zoom" in wset:
        if len(nums) >= 2:
            return {"action": "enhance", "x": nums[0], "y": nums[1]}
        return {"action": "enhance"}

    if "center" in wset or "focus" in wset or "target" in wset or "lock" in wset:
        if len(nums) >= 2:
            return {"action": "center", "x": nums[0], "y": nums[1]}
        return {"action": "center"}

    if len(nums) == 2 and len(words) <= 3:
        # Just two coordinates: "224 to 176" -> go there.
        return {"action": "center", "x": nums[0], "y": nums[1]}
    return None


def parse(text: str) -> list[dict[str, Any]]:
    """Parse an utterance into one or more actions.

    Unrecognised clauses come back as {"action": "unknown", "text": ...}
    so the screen can say it didn't understand.
    """
    actions: list[dict[str, Any]] = []
    # "Wait a minute, go back" is one step back, not two.
    text = re.sub(r"\bwait a (?:minute|second|sec)\b[\s,.!]*(?=go back\b)", "", text or "", flags=re.I)
    for clause in _split_clauses(text):
        # A clause may still hold two commands joined by a comma,
        # e.g. "track 45 right, stop".
        pieces = [p for p in re.split(r",(?!\s*\d)", clause) if p.strip()]
        parsed_any = False
        pending: list[dict[str, Any]] = []
        for piece in pieces:
            act = parse_clause(piece)
            if act:
                pending.append(act)
                parsed_any = True
        if not parsed_any:
            # Try the clause whole in case a comma split numbers apart.
            act = parse_clause(clause)
            if act:
                pending = [act]
            elif _normalise(clause):
                pending = [{"action": "unknown", "text": clause.strip()}]
        actions.extend(pending)
    return actions
