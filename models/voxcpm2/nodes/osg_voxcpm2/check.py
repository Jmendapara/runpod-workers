"""What a finished part is checked for before it is kept (measured 2026-12-26).

  said          1 of 27 runs with a described voice was a mumble with none of the text in it.
  wrong_voice   "Elderly man. Male voice. ..." came back as a woman in 2 of 6 runs, whatever the wording.
  extra_words   a copied voice first finishes what was being said in the recording ("Anyway, this mug ...")
                in 1 of 12 runs, also when the recording ends at a pause.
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


def _words(text):
    return re.findall(r"[^\W_]+", re.sub(r"['’]", "", str(text or "").lower()))


def extra_words(text, heard):
    """How many words were said before the text began. Only counts when the text's own first two words are
    heard a little later, so a number or a name written another way never does."""
    want, got = _words(text)[:2], _words(heard)
    if len(want) < 2 or got[:2] == want:
        return 0
    return next((k for k in range(1, 7) if got[k:k + 2] == want), 0)


def said(text, heard):
    """How much of the text is heard, 0 to 1. Words where the language has spaces, else characters."""
    want, got = _words(text), _words(heard)
    if len(want) < 3:
        want, got = list("".join(want)), list("".join(got))
    if not want:
        return 1.0
    return sum(m.size for m in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks()) / len(want)


def wrong(text, heard, who=None, hz=None):
    """0 for a part to keep; the higher, the worse. A number written another way costs some of `said`,
    so only a part with most of its text missing counts."""
    share = said(text, heard)
    return (1000 * (1 - share) if share < 0.5 else 0) + 100 * extra_words(text, heard) + voice_miss(who, hz)
