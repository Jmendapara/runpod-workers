"""Splits long text into groups of whole sentences, so each group is short enough to stay steady."""
import re

# After . ! ? … and a space, or after the full-width marks, which have no space behind them.
_SENTENCES = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？])\s*")
_CLAUSES = re.compile(r"(?<=[,;:])\s+|(?<=[，、；：])\s*")


def _pieces(sentence, limit):
    """A sentence that is far too long alone: cut at commas, then at words, then anywhere."""
    if len(sentence) <= limit:
        return [sentence]
    for rule in (_CLAUSES, re.compile(r"\s+")):
        parts = [p for p in rule.split(sentence) if p]
        if len(parts) > 1:
            return [q for p in parts for q in _pieces(p, limit)]
    return [sentence[i:i + limit] for i in range(0, len(sentence), limit)]


def split_text(text, target):
    text = " ".join(str(text or "").split())
    if not text:
        return []
    if target <= 0 or len(text) <= target * 1.3:
        return [text]
    out, cur = [], ""
    for sentence in filter(None, _SENTENCES.split(text)):
        for piece in _pieces(sentence, int(target * 1.3)):
            gap = " " if cur and (cur[-1].isascii() or piece[0].isascii()) else ""
            if cur and len(cur) + len(gap) + len(piece) > target:
                out.append(cur)
                cur = piece
            else:
                cur = f"{cur}{gap}{piece}"
    if cur:
        out.append(cur)
    return out
