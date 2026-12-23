"""Names the speech recognizer gets wrong, put right from a list the user keeps.

A speech model picks the most common spelling of what it hears: "Lex
Friedman" for Lex Fridman, "Anya Sorenson" for Anya Sorensen. The model
that reads the transcript never hears the voice, so the wrong name is typed
into a search field as it stands. With

    names = ["Lex Fridman", "Anya Sorensen"]

in the config, words in a transcript that sound like one of these names are
replaced by it, before anything else reads the transcript (the requests that
need no model included).

A name is matched against runs of as many words as it has (one more and one
fewer too: "Free Fall" for Freefall), by spelling and by a rough sound key
(c and k alike, ph and f, doubled letters once, vowels after the first
letter ignored). Both have to be close: sound alone makes "Peter" of
"potter". It is deliberately cautious: a transcript garbled past
recognition ("on yes or in sun" for "Anya Sorensen") is not something a
word list can mend; for that the model is also given the audio
(local_omni_hears = "both").
"""

from __future__ import annotations

import difflib
import re

SPELLING = 0.74  # how alike the letters must be
SOUND = 0.8  # and the sound keys
_WORD = re.compile(r"[^\W\d_]+(?:['’.-][^\W\d_]+)*", re.UNICODE)
_SOUND_SUBS = [
    ("ph", "f"), ("ck", "k"), ("sch", "sk"), ("gh", "g"), ("kn", "n"), ("wr", "r"), ("dh", "d"), ("th", "t"),
    ("ie", "i"), ("ee", "i"), ("ea", "i"), ("ei", "i"), ("y", "i"), ("c", "k"), ("q", "k"), ("z", "s"), ("x", "ks"),
    ("v", "f"), ("w", "f"),
]  # fmt: skip


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def sound(text: str) -> str:
    """A rough key for how `text` sounds: enough to tell Fridman from Freeman."""
    s = _letters(text)
    for a, b in _SOUND_SUBS:
        s = s.replace(a, b)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s[:1] + re.sub(r"[aeiou]", "", s[1:])


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _alike(said: str, name: str) -> float:
    """0 when `said` is not `name` misheard, else how sure (0..1)."""
    a, b = _letters(said), _letters(name)
    if not a or not b or a[0] != b[0] and sound(said)[:1] != sound(name)[:1]:
        return 0.0
    spelling, heard = _ratio(a, b), _ratio(sound(said), sound(name))
    if spelling < SPELLING or heard < SOUND:
        return 0.0
    return (spelling + heard) / 2


def same(said: str, name: str) -> bool:
    """`said` is `name`, as written or as the recognizer might have heard it."""
    return _letters(said) == _letters(name) or _alike(said, name) > 0


def correct(text: str, names: list[str]) -> str:
    """`text` with words that sound like one of `names` replaced by that name.

    Words already spelled as the name are left alone (only their case is the
    list's). Nothing else in the text changes, punctuation included.
    """
    names = [n.strip() for n in names if isinstance(n, str) and len(_letters(n)) >= 3]
    if not text or not names:
        return text
    words = list(_WORD.finditer(text))
    taken: list[tuple[int, int, str, float]] = []  # start char, end char, name, score
    for name in sorted(names, key=len, reverse=True):
        n = max(1, len(name.split()))
        for size in sorted({n, n + 1, max(1, n - 1)}):
            for i in range(0, len(words) - size + 1):
                start, end = words[i].start(), words[i + size - 1].end()
                said = text[start:end]
                # A run of another length is the same name written apart or
                # together ("free fall"), never the name with a word beside it.
                if abs(len(_letters(said)) - len(_letters(name))) > (1 if size != n else 3):
                    continue
                if _letters(said) == _letters(name):
                    score = 1.0 if said != name else 0.0  # the same letters: only the list's spacing and case
                else:
                    score = _alike(said, name)
                if score > 0:
                    taken.append((start, end, name, score))
    if not taken:
        return text
    # The surest matches first; none may overlap one already kept.
    kept: list[tuple[int, int, str]] = []
    for start, end, name, _ in sorted(taken, key=lambda t: (-t[3], t[0])):
        if all(end <= s or start >= e for s, e, _ in kept):
            kept.append((start, end, name))
    out = text
    for start, end, name in sorted(kept, reverse=True):
        out = out[:start] + name + out[end:]
    return out


_SPELLED = re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\.?[ ,-]+){2,}[A-Za-z](?![A-Za-z])\.?")


def spelled(text: str) -> str:
    """A word said letter by letter, as the recognizer writes it ("L. E. X.",
    "J E V"), as the word: three letters or more, so "a b" and initials stay."""

    def join(m: re.Match) -> str:
        letters = re.sub(r"[^A-Za-z]", "", m.group(0))
        tail = "." if m.group(0).endswith(".") and m.end() == len(text) else ""
        return letters[0].upper() + letters[1:].lower() + tail

    return _SPELLED.sub(join, text)
