"""What a finished part is checked for before it is kept (measured 2026-12-26).

  said          1 of 27 runs with a described voice was a mumble with none of the text in it.
  wrong_voice   "Elderly man. Male voice. ..." came back as a woman in 2 of 6 runs, whatever the wording.
  off_text      a copied voice carries on from the recording: words before the text ("Anyway, this mug ...",
                1 of 12 runs) or instead of its first ones ("Yeah, and I just" for "Good evening. I just").
"""
import re
from difflib import SequenceMatcher

import numpy as np

# Between a man's and a woman's usual pitch. High men and low women overlap here, so only a clear miss counts.
MAN_BELOW = 190.0
WOMAN_ABOVE = 140.0
RATE = 16000


def asked_for(description):
    """'man' or 'woman' when the description opens with the person ("Elderly man. Male voice. ..."), else None."""
    said = re.match(r"[^.]*\.\s*(male|female) voice\b", str(description or ""), re.I)
    # A whisper has no pitch to go by.
    if not said or re.search(r"whisper", description, re.I):
        return None
    return "man" if said.group(1).lower() == "male" else "woman"


def pitch(wav, sr, seconds=8):
    """The middle pitch of the voiced sound in Hz, or None when there is too little of it."""
    step = max(1, sr // RATE)
    x = np.asarray(wav[: seconds * sr], dtype=np.float64)
    x = x[: len(x) // step * step].reshape(-1, step).mean(axis=1)
    rate = sr / step
    size, hop = int(rate * 0.04), int(rate * 0.02)
    low, high = int(rate / 450), int(rate / 65)
    if len(x) < size + high:
        return None
    starts = range(0, len(x) - size - high, hop)
    level = np.array([np.sqrt(np.mean(x[s:s + size] ** 2)) for s in starts])
    found = []
    for s, loud in zip(starts, level):
        if loud < 0.25 * np.percentile(level, 95) or loud < 1e-4:
            continue
        a = x[s:s + size]
        # How alike the sound is to itself a little later: 1 at every whole number of periods.
        alike = np.array([np.dot(a, x[s + k:s + k + size]) / (np.linalg.norm(a) * np.linalg.norm(x[s + k:s + k + size]) + 1e-12)
                          for k in range(low, high)])
        best = alike.max()
        if best < 0.7:
            continue
        # The first peak close to the best one: later ones are the same voice, an octave down.
        k = next((i for i in range(1, len(alike) - 1)
                  if alike[i] >= 0.9 * best and alike[i] >= alike[i - 1] and alike[i] >= alike[i + 1]), int(alike.argmax()))
        found.append(rate / (k + low))
    return float(np.median(found)) if len(found) >= 15 else None


def voice_miss(who, hz):
    """How far (Hz) a voice is from the person asked for; 0 when it fits or can't be told."""
    if not who or hz is None:
        return 0.0
    return max(0.0, hz - MAN_BELOW) if who == "man" else max(0.0, WOMAN_ABOVE - hz)


# A sound to make, not words to say: "[laughing]", "[Question-ah]".
_TAG = re.compile(r"\[[A-Za-z]+(?:-[A-Za-z]+)?\]")
_TAG_NAMES = {"laughing", "laughter", "sigh", "question", "surprise", "dissatisfaction"}


def _without_tags(text):
    """The words to say, and whether a sound comes before them and after them."""
    text = str(text or "").strip()
    tags = list(_TAG.finditer(text))
    return _TAG.sub(" ", text), bool(tags) and tags[0].start() == 0, bool(tags) and tags[-1].end() >= len(text.rstrip(".!?… "))


def _words(text):
    return re.findall(r"[^\W_]+", re.sub(r"['’]", "", str(text or "").lower()))


def _differs(want, got):
    """Whether two short runs of words are different words, and not one written in two ways."""
    a, b = "".join(want), "".join(got)
    if re.search(r"\d", a + b):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.5


def off_text(text, heard):
    """How many words are said before the text or after it, or in place of its first or last ones."""
    text, sound_first, sound_last = _without_tags(text)
    want, got = _words(text), _words(heard)
    if len(want) < 4:
        return 0
    same = [m for m in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks() if m.size >= 2]
    if not same:
        return 0
    first, last = same[0], same[-1]
    off = 0
    for w, g, sound in ((want[:first.a], got[:first.b], sound_first), (want[last.a + last.size:], got[last.b + last.size:], sound_last)):
        # A laugh is heard as "ha ha ha", which is what was asked for. The tag read out loud is not.
        if sound and not w and len(g) <= 5 and not _TAG_NAMES & set(g):
            continue
        # One word heard as another one is Whisper's ear more often than the voice's mouth.
        if (g and not w) or len(w) > 1:
            off += max(len(w), len(g)) if _differs(w, g) else 0
    return off


def said(text, heard):
    """How much of the text is heard, 0 to 1. Words where the language has spaces, else characters."""
    want, got = _words(_without_tags(text)[0]), _words(heard)
    if len(want) < 3:
        want, got = list("".join(want)), list("".join(got))
    if not want:
        return 1.0
    return sum(m.size for m in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks()) / len(want)


def wrong(text, heard, who=None, hz=None):
    """0 for a part to keep; the higher, the worse. A number written another way costs some of `said`,
    so only a part with most of its text missing counts."""
    share = said(text, heard)
    return (1000 * (1 - share) if share < 0.5 else 0) + 100 * off_text(text, heard) + voice_miss(who, hz)
