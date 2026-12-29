"""Strict diplomatic Uppercase Greek NFD normalizer for early Christian papyri.

Design goals for Kraken CTC training on 2nd-4th c. CE Greek papyri:
1. Strict diplomatic scriptio continua: drop editorial word spaces, modern
   polytonic accents, breathings, and iota subscripts.
2. Uppercase Greek (Α-Ω) with unified sigma (Σ by default, or lunate Ϲ when
   ``use_lunate_sigma=True``) so probability mass is never split across σ/ς/ϲ.
3. Rich papyrological Leiden diacritics in Unicode NFD:
   - Combining dot below (U+0323) for uncertain/damaged visible letters.
   - Combining macron (U+0304) for nomina sacra overlines and numeral bars
     (both U+0304 and U+0305 are unified to U+0304).
   - Combining diaeresis (U+0308) for organic/inorganic trema on Ι/Υ.
4. CTC-safe visual lacuna encoding:
   - Supplied editorial restorations inside Leiden square brackets ``[...]``
     are NEVER kept as letters (CTC cannot align text to blank papyrus holes);
     instead, every physical lacuna is collapsed to a single ``…`` (U+2026) token.
   - Visible illegible ink traces (``[.]`` or Leiden trace dots ``.`` / ``̣``)
     are preserved as ``.`` (capped at ``max_consecutive_traces``).
   - Real scribal punctuation (high/middle stop ``·``, elision apostrophe ``ʼ``)
     is canonicalized and preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Iterable

# Canonical combining marks (NFD canonical order: underdot 220 < overline/diaeresis 230)
COMBINING_UNDERDOT = "\u0323"   # COMBINING DOT BELOW
COMBINING_OVERLINE = "\u0304"   # COMBINING MACRON (unified from U+0304 / U+0305)
COMBINING_DIAERESIS = "\u0308"  # COMBINING DIAERESIS

# Canonical scribal & damage tokens
LACUNA_MARKER = "\u2026"        # … (single CTC token for physical papyrus hole)
ILLEGIBLE_TRACE = "."           # single illegible ink trace
HIGH_STOP = "\u00b7"            # · (Greek ano teleia / middle/high stop)
APOSTROPHE = "\u02bc"           # ʼ (MODIFIER LETTER APOSTROPHE for elision)

BASE_GREEK_UPPER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
NUMERAL_LETTERS = "ϚϘϠ"

# Map variant Greek codepoints to canonical uppercase base letters
_VARIANT_LETTER_MAP = {
    "ς": "Σ",
    "σ": "Σ",
    "ϲ": "Σ",
    "Ϲ": "Σ",
    "ϐ": "Β",
    "ϑ": "Θ",
    "ϕ": "Φ",
    "ϖ": "Π",
    "ϰ": "Κ",
    "ϱ": "Ρ",
    "ϵ": "Ε",
    "϶": "Ε",
    "ϳ": "Ι",
    "ϛ": "Ϛ",
    "ϙ": "Ϙ",
    "ϡ": "Ϡ",
    "ϝ": "Ϝ",
}

# Combining marks we explicitly preserve (everything else, e.g. accents/breathings, is stripped)
_OVERLINE_ALIASES = {
    "\u0304",  # COMBINING MACRON
    "\u0305",  # COMBINING OVERLINE
    "\u035e",  # COMBINING DOUBLE MACRON
    "\ufe26",  # COMBINING CONJOINING MACRON
}

_UNDERDOT_ALIASES = {
    "\u0323",  # COMBINING DOT BELOW
    "\u0324",  # COMBINING DIAERESIS BELOW (rare typo for double underdot)
}

_DIAERESIS_ALIASES = {
    "\u0308",  # COMBINING DIAERESIS
}

# Punctuation & editorial normalization maps
_HIGH_STOP_ALIASES = {
    "\u00b7",  # MIDDLE DOT
    "\u0387",  # GREEK ANO TELEIA
    "\u2027",  # HYPHENATION POINT
    ":",       # Double dot / colon sometimes used for high stop
    ";",       # Greek question mark / semicolon in editorial text (rare in papyri)
}

_APOSTROPHE_ALIASES = {
    "'",
    "\u2019",  # RIGHT SINGLE QUOTATION MARK
    "\u02bc",  # MODIFIER LETTER APOSTROPHE
    "\u1fbd",  # GREEK KORONIS
    "\u1fbf",  # GREEK PSILI used as apostrophe
}

# Regex patterns for plain-text Leiden conventions (when normalizing non-XML text)
# Editorial expansions in parentheses: (αι) -> dropped (only visible abbreviation kept)
_RE_EDITORIAL_EXPANSION = re.compile(r"\([^()]*\)")
# Editorial deletions / omissions in angle or curly brackets: <α>, {α}
_RE_ANGLE_SUPPLIED = re.compile(r"<[^<>]*>")
_RE_CURLY_BRACKETS = re.compile(r"[{}]")
# Half-brackets (editorial restorations from parallel witnesses): ⸢...⸣ -> keep inner visible text
_RE_HALF_BRACKETS = re.compile(r"[⸢⸣⌈⌉⌊⌋]")
# Square-bracket lacunae: [εν αρχ] or [...] or [ca.5] or [.?] -> physical lacuna
_RE_SQUARE_LACUNA = re.compile(r"\[[^\]]*\]")
# Unmatched opening/closing square brackets at broken line ends (e.g. "ΕΝ ΑΡΧ[" or "]ΗΝ Ο ΛΟΓΟΣ")
_RE_OPEN_END_LACUNA = re.compile(r"\[[^\]]*$")
_RE_CLOSE_START_LACUNA = re.compile(r"^[^\[]*\]")
# Standalone Leiden trace-dot expressions like ".3" or "ca.2" or bare underdot "̣"
_RE_TRACE_COUNT = re.compile(r"\.(\d+)")
# Collapse multiple lacuna markers
_RE_MULTI_LACUNA = re.compile(r"…+")
# Collapse excessive trace dots
_RE_STRIKETHROUGH = re.compile(r"⟦[^⟧]*⟧")


@dataclass
class NormalizationConfig:
    """Configuration for diplomatic Uppercase Greek NFD normalization."""

    use_lunate_sigma: bool = False
    keep_overlines: bool = True
    keep_underdots: bool = True
    keep_diaeresis: bool = True
    keep_high_stop: bool = True
    keep_apostrophe: bool = True
    keep_lacuna_marker: bool = True
    keep_illegible_traces: bool = True
    keep_numeral_letters: bool = True
    strip_spaces: bool = True
    max_consecutive_traces: int = 4
    extra_allowed_chars: tuple[str, ...] = field(default_factory=tuple)

    def allowed_charset(self) -> set[str]:
        """Return the exact set of allowed Unicode codepoints (in NFD)."""
        sigma = "Ϲ" if self.use_lunate_sigma else "Σ"
        letters = set(BASE_GREEK_UPPER.replace("Σ", sigma))
        if self.keep_numeral_letters:
            letters.update(NUMERAL_LETTERS)
        if self.keep_overlines:
            letters.add(COMBINING_OVERLINE)
        if self.keep_underdots:
            letters.add(COMBINING_UNDERDOT)
        if self.keep_diaeresis:
            letters.add(COMBINING_DIAERESIS)
        if self.keep_high_stop:
            letters.add(HIGH_STOP)
        if self.keep_apostrophe:
            letters.add(APOSTROPHE)
        if self.keep_lacuna_marker:
            letters.add(LACUNA_MARKER)
        if self.keep_illegible_traces:
            letters.add(ILLEGIBLE_TRACE)
        if not self.strip_spaces:
            letters.add(" ")
        letters.update(self.extra_allowed_chars)
        return letters


def _expand_trace_counts(text: str, max_traces: int) -> str:
    """Convert shorthand trace counts like '.3' into '...' (capped)."""

    def _repl(match: re.Match[str]) -> str:
        n = min(int(match.group(1)), max_traces)
        return ILLEGIBLE_TRACE * max(1, n)

    return _RE_TRACE_COUNT.sub(_repl, text)


def _preprocess_leiden_brackets(text: str, config: NormalizationConfig) -> str:
    """Handle plain-text Leiden conventions before character-level normalization."""
    # Remove scribal erasures ⟦...⟧ -> treat as lacuna or drop
    text = _RE_STRIKETHROUGH.sub(LACUNA_MARKER if config.keep_lacuna_marker else "", text)

    # Remove editorial expansions like θ(εο)ς -> θς (keep only what is on the papyrus)
    text = _RE_EDITORIAL_EXPANSION.sub("", text)

    # Remove editorial additions <α> (text editor thinks scribe omitted)
    text = _RE_ANGLE_SUPPLIED.sub("", text)

    # Curly brackets {α} denote superfluous letters actually written by scribe -> keep ink
    text = _RE_CURLY_BRACKETS.sub("", text)

    # Half-brackets denote partially damaged letters restored from parallels -> keep letters
    text = _RE_HALF_BRACKETS.sub("", text)

    # Replace physical lacunae [...] with single lacuna marker (NEVER keep supplied letters!)
    lacuna_repl = LACUNA_MARKER if config.keep_lacuna_marker else ""
    text = _RE_SQUARE_LACUNA.sub(lacuna_repl, text)

    # Handle unmatched brackets from line-spanning lacunae
    if "[" in text:
        text = _RE_OPEN_END_LACUNA.sub(lacuna_repl, text)
    if "]" in text:
        text = _RE_CLOSE_START_LACUNA.sub(lacuna_repl, text)

    # Expand shorthand trace counts like .3 -> ...
    if config.keep_illegible_traces:
        text = _expand_trace_counts(text, config.max_consecutive_traces)

    # Convert explicit ellipses '...' (3+ ASCII dots) only if user passed plain '...'?
    # Note: in papyrology '...' means 3 illegible ink traces, whereas '[...]' (already handled above)
    # is a physical lacuna! So keep '...' as trace dots (capped by max_consecutive_traces).
    return text


def normalize_leiden_diplomatic(
    text: str,
    config: NormalizationConfig | None = None,
    *,
    is_plain_leiden: bool = True,
) -> str:
    """Normalize a Greek manuscript transcription into strict diplomatic Uppercase NFD.

    Parameters
    ----------
    text:
        Input transcription line (either plain Leiden text or pre-parsed XML stream).
    config:
        Normalization options. Defaults to standard Uppercase Greek NFD with
        overlines, underdots, diaeresis, high stop, apostrophe, lacuna ``…``,
        and trace dot ``.``.
    is_plain_leiden:
        When True (default), preprocesses plain-text Leiden bracket syntax
        (``[...]``, ``(...)``, ``<...>``, ``{...}``, ``⟦...⟧``). Set to False when
        calling from an XML parser that already converted structural tags.

    Returns
    -------
    str
        Canonical NFD string ready for Kraken training or evaluation.
    """
    if config is None:
        config = NormalizationConfig()

    if not text:
        return ""

    if is_plain_leiden:
        text = _preprocess_leiden_brackets(text, config)

    # Step 1: Decompose everything to NFD so base letters and combining marks are separated
    decomposed = unicodedata.normalize("NFD", text)

    sigma_char = "Ϲ" if config.use_lunate_sigma else "Σ"
    base_greek_set = set(BASE_GREEK_UPPER) | set(NUMERAL_LETTERS)

    out: list[str] = []
    # Track combining marks attached to the immediately preceding base letter
    last_was_letter = False
    seen_marks_on_letter: set[str] = set()

    for ch in decomposed:
        cat = unicodedata.category(ch)

        # Combining marks (Mn)
        if cat == "Mn":
            if not last_was_letter:
                # Standalone underdot '̣' or space+underdot in Leiden text denotes an illegible trace
                if ch in _UNDERDOT_ALIASES and config.keep_illegible_traces:
                    out.append(ILLEGIBLE_TRACE)
                    last_was_letter = False
                    seen_marks_on_letter.clear()
                continue

            canonical_mark: str | None = None
            if ch in _OVERLINE_ALIASES and config.keep_overlines:
                canonical_mark = COMBINING_OVERLINE
            elif ch in _UNDERDOT_ALIASES and config.keep_underdots:
                canonical_mark = COMBINING_UNDERDOT
            elif ch in _DIAERESIS_ALIASES and config.keep_diaeresis:
                canonical_mark = COMBINING_DIAERESIS

            if canonical_mark and canonical_mark not in seen_marks_on_letter:
                out.append(canonical_mark)
                seen_marks_on_letter.add(canonical_mark)
            continue

        # Reset mark tracking for non-combining character
        last_was_letter = False
        seen_marks_on_letter.clear()

        # Whitespace
        if ch.isspace():
            if not config.strip_spaces:
                if out and out[-1] != " ":
                    out.append(" ")
            continue

        # Editorial hyphenation at line breaks or soft hyphens -> drop
        if ch in {"-", "\u00ad", "\u2010", "\u2011"}:
            continue

        # Variant Greek letters
        if ch in _VARIANT_LETTER_MAP:
            mapped = _VARIANT_LETTER_MAP[ch]
            if mapped == "Σ":
                mapped = sigma_char
            if mapped in NUMERAL_LETTERS and not config.keep_numeral_letters:
                continue
            out.append(mapped)
            last_was_letter = True
            continue

        # Standard Greek letters (upper or lower)
        upper_ch = ch.upper()
        if upper_ch in base_greek_set:
            if upper_ch == "Σ":
                upper_ch = sigma_char
            if upper_ch in NUMERAL_LETTERS and not config.keep_numeral_letters:
                continue
            out.append(upper_ch)
            last_was_letter = True
            continue

        # Physical lacuna marker
        if ch == LACUNA_MARKER:
            if config.keep_lacuna_marker:
                out.append(LACUNA_MARKER)
            continue

        # Illegible ink trace dot
        if ch in {".", "?"}:
            if config.keep_illegible_traces and ch == ".":
                out.append(ILLEGIBLE_TRACE)
            continue

        # Scribal punctuation
        if ch in _HIGH_STOP_ALIASES:
            if config.keep_high_stop:
                out.append(HIGH_STOP)
            continue

        if ch in _APOSTROPHE_ALIASES:
            if config.keep_apostrophe:
                out.append(APOSTROPHE)
            continue

        if ch in config.extra_allowed_chars:
            out.append(ch)
            continue

        # Any other ASCII/editorial symbol (digits, Latin notes, slashes, etc.) is dropped

    result = "".join(out)

    # Collapse adjacent lacuna markers into a single token
    if config.keep_lacuna_marker:
        result = _RE_MULTI_LACUNA.sub(LACUNA_MARKER, result)

    # Cap consecutive illegible trace dots
    if config.keep_illegible_traces and config.max_consecutive_traces > 0:
        cap = config.max_consecutive_traces
        result = re.sub(rf"\.{{{cap + 1},}}", ILLEGIBLE_TRACE * cap, result)

    # Re-run Unicode NFD to guarantee canonical combining class order (U+0323 before U+0304/U+0308)
    result = unicodedata.normalize("NFD", result)

    if not config.strip_spaces:
        result = result.strip()

    return result


def strip_to_base_letters(text: str, *, use_lunate_sigma: bool = False) -> str:
    """Strip all combining marks, punctuation, lacunae, and traces to 24 base Greek letters.

    Used for Base-Letter-Only CER so evaluation separates actual letter
    misrecognition from subjective underdot/overline/lacuna disagreements.
    """
    cfg = NormalizationConfig(
        use_lunate_sigma=use_lunate_sigma,
        keep_overlines=False,
        keep_underdots=False,
        keep_diaeresis=False,
        keep_high_stop=False,
        keep_apostrophe=False,
        keep_lacuna_marker=False,
        keep_illegible_traces=False,
        keep_numeral_letters=True,
        strip_spaces=True,
    )
    return normalize_leiden_diplomatic(text, config=cfg, is_plain_leiden=False)


# Visual lookalikes emitted by multilingual OCR models (Latin/Cyrillic -> uppercase Greek)
# Used ONLY for draft-OCR alignment scoring and optional fallback post-normalization;
# ground-truth XML parsing uses strict normalize_leiden_diplomatic().
_VISUAL_HOMOGLYPH_MAP: dict[str, str] = {
    # Latin uppercase
    "A": "Α",
    "B": "Β",
    "C": "Σ",
    "E": "Ε",
    "H": "Η",
    "I": "Ι",
    "K": "Κ",
    "M": "Μ",
    "N": "Ν",
    "O": "Ο",
    "P": "Ρ",
    "T": "Τ",
    "X": "Χ",
    "Y": "Υ",
    "Z": "Ζ",
    # Latin lowercase / digits
    "a": "Α",
    "c": "Σ",
    "e": "Ε",
    "i": "Ι",
    "k": "Κ",
    "l": "Ι",
    "o": "Ο",
    "p": "Ρ",
    "x": "Χ",
    "y": "Υ",
    "0": "Ο",
    "1": "Ι",
    # Cyrillic uppercase
    "А": "Α",
    "В": "Β",
    "Г": "Γ",
    "Д": "Δ",
    "Е": "Ε",
    "З": "Ζ",
    "І": "Ι",
    "К": "Κ",
    "М": "Μ",
    "Н": "Η",
    "О": "Ο",
    "П": "Π",
    "Р": "Ρ",
    "С": "Σ",
    "Т": "Τ",
    "У": "Υ",
    "Ф": "Φ",
    "Х": "Χ",
    # Cyrillic lowercase
    "а": "Α",
    "е": "Ε",
    "і": "Ι",
    "к": "Κ",
    "о": "Ο",
    "р": "Ρ",
    "с": "Σ",
    "у": "Υ",
    "х": "Χ",
}


def fold_visual_homoglyphs_to_greek(text: str, *, use_lunate_sigma: bool = False) -> str:
    """Fold Latin/Cyrillic visual lookalikes to uppercase Greek characters.

    Intended solely for draft-OCR similarity scoring during alignment and
    optional fallback post-normalization, never for strict ground-truth auditing.
    """
    if not text:
        return ""
    sigma = "Ϲ" if use_lunate_sigma else "Σ"
    out: list[str] = []
    for ch in text:
        mapped = _VISUAL_HOMOGLYPH_MAP.get(ch)
        if mapped is not None:
            out.append(sigma if mapped == "Σ" else mapped)
        else:
            out.append(ch)
    return "".join(out)


def validate_alphabet(
    lines: Iterable[str],
    config: NormalizationConfig | None = None,
) -> dict[str, int]:
    """Audit normalized lines and return any out-of-schema codepoints with counts."""
    if config is None:
        config = NormalizationConfig()
    allowed = config.allowed_charset()
    unexpected: dict[str, int] = {}
    for line in lines:
        for ch in unicodedata.normalize("NFD", line):
            if ch not in allowed:
                unexpected[ch] = unexpected.get(ch, 0) + 1
    return unexpected

