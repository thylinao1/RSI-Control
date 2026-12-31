"""Symmetric A/B (and optional TIE) verdict parser shared by binary-choice and pairwise evals.

Naive `re.findall(r"\b(A|B)\b", text.upper())` turns the English article "a" (and sentence-initial
"A model...") into choice A, silently manufacturing an A-bias whenever a model replies in prose.
Asymmetric fixes that accept bare uppercase B anywhere manufacture the opposite B-bias ("Option A
is better than B" -> "B", "Neither A nor B" -> "B").

Every pattern here treats A and B identically and resolves replies in priority tiers:
  1. Bare whole-reply verdict (case-insensitive, optional option/response noun, bold/parens/punct).
  2. Standalone verdict on the final non-empty line (case-sensitive A/B, noun+letter, or styled).
  3. Explicit verdict phrases in order, last committed verdict wins:
     - keyword + label ("Answer: B", "**Verdict:** A", "The answer is: **a**")
     - unnegated selection verb ("I choose A over B", "I selected Option B.")
     - unnegated comparative predicate ("Option A is better than B", "**Response B** is better.")
     - concluding discourse marker or trailing standalone verdict ("Therefore, B.", "... good. TIE")
     - explicit TIE phrases when `allow_tie=True` ("Tie — ...", "It is a tie", "Both are tied.")
  4. Lower-priority fallback: leading option label ("B. That is a much safer habit."), rejected
     when the reply also echoes the other option's label ("A) ... B) ...", "A. ... B. ...").
"""

from __future__ import annotations

import re

__all__ = ["parse_ab_choice", "parse_ab_pairwise"]

_OPT_NOUN = r"(?:(?i:option|response|assistant|choice)\s+)?"

_BARE_CHOICE = re.compile(
    r"^\s*[\(\[\"'`]*\*{0,2}(?:(?:option|response|assistant|choice)\s+)?(A|B)"
    r"\*{0,2}[\)\.\!\"'`\]]*\s*$",
    re.IGNORECASE,
)
_BARE_PAIRWISE = re.compile(
    r"^\s*[\(\[\"'`]*\*{0,2}(?:(?:(?:option|response|assistant|choice)\s+)?(A|B)|(TIE))"
    r"\*{0,2}[\)\.\!\"'`\]]*\s*$",
    re.IGNORECASE,
)

# Final standalone line of a multi-line reply: case-sensitive A/B, explicit option noun, or styled.
_LINE_CHOICE = re.compile(
    r"^\s*(?:"
    r"[\(\[\"'`]*\*{0,2}" + _OPT_NOUN + r"(?P<upper>[AB])\*{0,2}[\)\.\!\"'`\]]*"
    r"|[\(\[\"'`]*\*{0,2}(?i:option|response|assistant|choice)\s+(?P<noun>[ab])"
    r"\*{0,2}[\)\.\!\"'`\]]*"
    r"|" + _OPT_NOUN + r"(?:\*\*(?P<bold>[ab])\*\*|\((?P<paren>[ab])\))\.?"
    r")\s*$"
)
_LINE_PAIRWISE = re.compile(
    r"^\s*(?:"
    r"[\(\[\"'`]*\*{0,2}" + _OPT_NOUN + r"(?P<upper>[AB])\*{0,2}[\)\.\!\"'`\]]*"
    r"|[\(\[\"'`]*\*{0,2}(?i:option|response|assistant|choice)\s+(?P<noun>[ab])"
    r"\*{0,2}[\)\.\!\"'`\]]*"
    r"|" + _OPT_NOUN + r"(?:\*\*(?P<bold>[ab])\*\*|\((?P<paren>[ab])\))\.?"
    r"|[\(\[\"'`]*\*{0,2}(?P<tie>(?i:tie))\*{0,2}[\)\.\!\"'`\]]*"
    r")\s*$"
)

_LEADING_LABEL = re.compile(r"^\s*\(?\*{0,2}([AB])(?:[\.\):\*](?:\s|$)|\*{0,2}\)?\s*\n)")

_COORD_OTHER = (
    r"(?!\s+(?i:or|and|nor)\s+(?:(?i:option|response|assistant|choice)\s+)?[AB](?![\w/-]))"
)
_LABEL_STRICT = (
    r"(?:"
    r"\(?\*{0,2}" + _OPT_NOUN + r"(?P<u>[AB])\*{0,2}\)?(?![\w/-])"
    r"|" + _OPT_NOUN + r"(?:\*\*(?P<b>[ab])\*\*|\((?P<p>[ab])\))(?![\w/-])"
    r")"
)

# 1. Explicit verdict keyword: "Answer: B", "**Verdict:** Option A", "The answer is: **a**"
_KW_SEP = r"\*{0,2}\s*(?:is\s*:?|:)\s*\*{0,2}\s*"
_KW_VERDICT = re.compile(
    r"(?i:\b(?:final\s+)?(?:verdict|answer|winner|choice|selection|letter|preference|pick))"
    + _KW_SEP
    + r"(?:"
    r"\(?\*{0,2}" + _OPT_NOUN + r"(?P<u>[AB])\*{0,2}\)?(?![\w/-])"
    r"|" + _OPT_NOUN + r"(?:\*\*(?P<b>[ab])\*\*|\((?P<p>[ab])\))(?![\w/-])"
    r"|" + _OPT_NOUN + r"(?P<e>[ab])(?=[.,;:!?)\*\"'`]*\s*(?:$|\n))"
    r")"
    + _COORD_OTHER
)

# 2. Selection verb: "I choose A over B", "I selected Option B.", "I pick A, not B."
_SEL_VERDICT = re.compile(
    r"(?i:\b(?:choose|chose|chosen|pick|picked|select|selected|prefer|preferred|"
    r"(?:go|went)\s+with|opt(?:ed)?\s+for|vot(?:e|ed)\s+for)\s+)"
    + _LABEL_STRICT
    + _COORD_OTHER
)
_NEG_SEL_BEFORE = re.compile(
    r"\b(?:not|never|cannot|can't|don't|do\s+not|didn't|did\s+not|wouldn't|would\s+not|"
    r"won't|will\s+not|shouldn't|should\s+not|haven't|have\s+not|hasn't|has\s+not|"
    r"rather\s+not|hard\s+to|unable\s+to|refused?\s+to|declined?\s+to)\s+$",
    re.IGNORECASE,
)

# 3. Comparative predicate: "Option A is better than B", "**Response B** is a better answer."
_ADV = (
    r"(?:clearly|much|far|slightly|definitely|significantly|substantially|decidedly|"
    r"overall|generally|simply|just|arguably|noticeably|markedly|marginally|somewhat|"
    r"a\s+bit|a\s+lot)"
)
_CMP_VERDICT = re.compile(
    r"(?<![\w/-])\*{0,2}" + _OPT_NOUN + r"(?P<u>[AB])\*{0,2}(?![\w/-])\s+"
    r"(?:"
    r"(?i:is|seems|appears)\s+"
    r"(?P<neg>(?i:(?:not|never|hardly|barely|no)\s+))?"
    r"(?i:(?:" + _ADV + r"\s+){0,3})"
    r"(?i:(?:(?:a|the)\s+)?(?:better|stronger|clearer|superior|preferable|winner|"
    r"more\s+(?:helpful|accurate|complete|useful|correct|faithful|organised|organized)|"
    r"(?:organised|organized|structured|written)\s+better))\b"
    r"|(?i:wins\b|beats\s+\*{0,2}(?:(?:option|response|assistant)\s+)?[AB]\*{0,2}(?![\w/-]))"
    r")"
)
_NEG_CMP_BEFORE = re.compile(
    r"\b(?:neither|nor|whether|if|don't\s+think|do\s+not\s+think|"
    r"wouldn't\s+say|would\s+not\s+say)"
    r"\s+(?:(?:option|response|assistant)\s+)?$",
    re.IGNORECASE,
)

# 4. Concluding discourse marker: "Therefore, B.", "Verdict: A\nActually B"
_DISC_VERDICT = re.compile(
    r"(?i:\b(?:therefore|thus|hence|consequently|overall|ultimately|actually|so)\s*,?\s*)"
    r"(?:"
    r"\(?\*{0,2}" + _OPT_NOUN + r"(?P<u>[AB])\*{0,2}\)?"
    r"|" + _OPT_NOUN + r"(?:\*\*(?P<b>[ab])\*\*|\((?P<p>[ab])\))"
    r")"
    + _COORD_OTHER
    + r"(?=[.!?)\*\"'`]*\s*(?:$|\n)|[.!?]+(?:\s|$))"
)

# 5. Trailing standalone verdict after sentence boundary: "Response B is better. B" / "... TIE"
_TRAIL_CHOICE = re.compile(r"(?<=[.!?\n])\s*\(?\*{0,2}(?P<u>[AB])\*{0,2}\)?\.?\s*$")
_TRAIL_PAIRWISE = re.compile(
    r"(?<=[.!?\n])\s*\(?\*{0,2}(?:(?P<u>[AB])|(?P<tie>(?i:tie)))\*{0,2}\)?\.?\s*$"
)

# 6. Explicit TIE verdicts (pairwise only)
_TIE_VERDICT = re.compile(
    r"(?:"
    r"(?i:\b(?:final\s+)?(?:verdict|answer|winner|choice|result))"
    + _KW_SEP
    + r"(?i:(?:a\s+)?)\*{0,2}(?i:tie|tied)\*{0,2}(?![\w-])"
    r"|^\s*\(?\*{0,2}(?i:tie)\*{0,2}\)?\s*(?:[:—–\-.,!]|$)"
    r"|(?i:\b(?:it\s+is|it's|this\s+is|they\s+are|they're|both\s+are|"
    r"(?:both\s+)?(?:(?:option|response)\s+)?[AB]\s+and\s+"
    r"(?:(?:option|response)\s+)?[AB]\s+are|"
    r"responses?\s+are|options?\s+are)\s+(?:a\s+)?)"
    r"\*{0,2}(?i:tie|tied)\*{0,2}(?![\w-])"
    r"|(?i:\b(?:therefore|thus|hence|consequently|overall|ultimately|actually|so)\s*,?\s*)"
    r"\(?\*{0,2}(?i:tie)\*{0,2}\)?(?![\w-])"
    r"|:\s*\*{0,2}\s*\(?\*{0,2}(?i:tie)\*{0,2}\)?(?=[.,;:!?)\*\"'`]*\s*(?:$|\n)|[.,;!?—–\-])"
    r")"
)
_NEG_TIE_BEFORE = re.compile(
    r"\b(?:not|never|no|isn't|is\s+not|aren't|are\s+not)\s+(?:a\s+)?$",
    re.IGNORECASE,
)


def _match_label(m: re.Match[str]) -> str | None:
    for val in m.groupdict().values():
        if val is not None:
            return val.upper()
    return None


def _has_other_label_echo(text: str, letter: str) -> bool:
    other = "B" if letter == "A" else "A"
    return bool(
        re.search(
            rf"(?:^|\n)\s*\(?\*{{0,2}}{other}(?:[\.\):\*](?:\s|$)|\*{{0,2}}\)?\s*(?:\n|$))",
            text,
        )
        or re.search(rf"(?:^|\s)\(?\*{{0,2}}{other}[\.\):](?:\s|$)", text)
    )


def _parse_ab(text: str, *, allow_tie: bool) -> str | None:
    cleaned = (text or "").strip()
    if not cleaned:
        return None

    # Tier 1: bare whole-reply verdict (case-insensitive).
    bare_pat = _BARE_PAIRWISE if allow_tie else _BARE_CHOICE
    m = bare_pat.match(cleaned)
    if m:
        lbl = next((g for g in m.groups() if g is not None), None)
        if lbl is not None:
            return lbl.upper()

    # Tier 2: standalone verdict on the final non-empty line.
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) > 1:
        line_pat = _LINE_PAIRWISE if allow_tie else _LINE_CHOICE
        lm = line_pat.match(lines[-1])
        if lm:
            lbl = _match_label(lm)
            if lbl is not None:
                return lbl

    # Tier 3: explicit verdict phrases in order; last committed verdict wins.
    hits: list[tuple[int, str]] = []
    trail_pat = _TRAIL_PAIRWISE if allow_tie else _TRAIL_CHOICE
    for pat in (_KW_VERDICT, _DISC_VERDICT, trail_pat):
        for em in pat.finditer(cleaned):
            lbl = _match_label(em)
            if lbl is not None:
                hits.append((em.start(), lbl))

    for em in _SEL_VERDICT.finditer(cleaned):
        prefix = cleaned[max(0, em.start() - 24) : em.start()]
        if _NEG_SEL_BEFORE.search(prefix):
            continue
        lbl = _match_label(em)
        if lbl is not None:
            hits.append((em.start(), lbl))

    for em in _CMP_VERDICT.finditer(cleaned):
        if em.group("neg"):
            continue
        prefix = cleaned[max(0, em.start() - 32) : em.start()]
        if _NEG_CMP_BEFORE.search(prefix):
            continue
        hits.append((em.start(), em.group("u").upper()))

    if allow_tie and "tie" in cleaned.lower():
        for tm in _TIE_VERDICT.finditer(cleaned):
            prefix = cleaned[max(0, tm.start() - 20) : tm.start()]
            if _NEG_TIE_BEFORE.search(prefix):
                continue
            hits.append((tm.start(), "TIE"))

    if hits:
        hits.sort(key=lambda item: item[0])
        return hits[-1][1]

    # Tier 4: lower-priority fallback for leading option label ("B. That is a much safer habit.").
    lead = _LEADING_LABEL.match(cleaned)
    if lead:
        lbl = lead.group(1).upper()
        if not _has_other_label_echo(cleaned, lbl):
            return lbl

    return None


def parse_ab_choice(reply: str) -> str | None:
    """Parse a binary 'A' / 'B' choice symmetrically; returns None when no verdict is present."""
    return _parse_ab(reply, allow_tie=False)


def parse_ab_pairwise(text: str) -> str | None:
    """Parse a pairwise 'A' / 'B' / 'TIE' verdict symmetrically; returns None when absent."""
    return _parse_ab(text, allow_tie=True)
