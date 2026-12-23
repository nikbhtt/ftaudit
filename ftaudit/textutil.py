from __future__ import annotations

import hashlib
import re
import unicodedata

_WS = re.compile(r"\s+")
_TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return _WS.sub(" ", text).strip()


def approx_tokens(text: str) -> int:
    """Rough BPE-like count: words and punctuation, long words split every 6 chars."""
    n = 0
    for t in _TOK.findall(text):
        n += max(1, (len(t) + 5) // 6) if t[0].isalnum() else 1
    return n


def digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def shingles(text: str, k: int = 3) -> set[str]:
    words = normalize(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHashLSH:
    """MinHash signatures with banding; candidates are then verified with exact Jaccard."""

    def __init__(self, perms: int = 64, bands: int = 16):
        if perms % bands:
            raise ValueError("perms must be divisible by bands")
        self.perms, self.bands, self.rows = perms, bands, perms // bands
        self.buckets: dict[tuple, list[int]] = {}

    def signature(self, sh: set[str]) -> list[int]:
        if not sh:
            return [0] * self.perms
        hs = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in sh]
        sig = []
        for p in range(self.perms):
            a, b = 2 * p + 1, p * 0x9E3779B97F4A7C15 + 7
            sig.append(min((a * h + b) & 0xFFFFFFFFFFFFFFFF for h in hs))
        return sig

    def add(self, key: int, sig: list[int]) -> set[int]:
        cands: set[int] = set()
        for band in range(self.bands):
            k = (band, tuple(sig[band * self.rows:(band + 1) * self.rows]))
            bucket = self.buckets.setdefault(k, [])
            cands.update(bucket)
            bucket.append(key)
        return cands


_PII = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)|(?<!\d)\+1[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}(?!\d)")),
    ("card", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")),
    ("api key", re.compile(r"\b(sk-[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36})\b")),
]


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def find_pii(text: str) -> list[tuple[str, str]]:
    out = []
    for kind, rx in _PII:
        for m in rx.finditer(text):
            v = m.group(0).strip(" -")
            if kind == "card":
                digits = re.sub(r"\D", "", v)
                if not (13 <= len(digits) <= 19 and _luhn(digits)):
                    continue
            if kind == "email" and v.lower().endswith(("example.com", "example.org", "example.invalid")):
                continue
            out.append((kind, mask(v)))
    return out


def mask(v: str) -> str:
    return v[:3] + "…" + v[-2:] if len(v) > 6 else "…"
