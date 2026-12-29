"""Unit tests for strict diplomatic Uppercase Greek NFD Leiden normalization."""

import unicodedata

from papyri_htr.normalization import (
    COMBINING_DIAERESIS,
    COMBINING_OVERLINE,
    COMBINING_UNDERDOT,
    HIGH_STOP,
    LACUNA_MARKER,
    NormalizationConfig,
    fold_visual_homoglyphs_to_greek,
    normalize_leiden_diplomatic,
    strip_to_base_letters,
    validate_alphabet,
)


def test_scriptio_continua_uppercase_and_polytonic_stripping():
    raw = "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν"
    out = normalize_leiden_diplomatic(raw)
    assert out == "ΕΝΑΡΧΗΗΝΟΛΟΓΟΣΚΑΙΟΛΟΓΟΣΗΝΠΡΟΣΤΟΝΘΕΟΝ"
    assert " " not in out
    assert "ς" not in out and "ϲ" not in out


def test_lunate_sigma_option():
    cfg = NormalizationConfig(use_lunate_sigma=True)
    out = normalize_leiden_diplomatic("ὁ λόγος καὶ θ̅ς̅", cfg)
    assert out == f"ΟΛΟΓΟϹΚΑΙΘ{COMBINING_OVERLINE}Ϲ{COMBINING_OVERLINE}"


def test_nomina_sacra_overline_and_underdot_canonical_nfd_order():
    raw = "κ\u0305\u0323ς\u0304\u0323"
    out = normalize_leiden_diplomatic(raw)
    expected = unicodedata.normalize(
        "NFD",
        f"Κ{COMBINING_UNDERDOT}{COMBINING_OVERLINE}Σ{COMBINING_UNDERDOT}{COMBINING_OVERLINE}",
    )
    assert out == expected
    assert "\u0305" not in out


def test_leiden_lacuna_strips_supplied_restorations():
    raw = "[εν αρχ]η ην ο λ[ογος] .2"
    out = normalize_leiden_diplomatic(raw)
    assert out == f"{LACUNA_MARKER}ΗΗΝΟΛ{LACUNA_MARKER}.."


def test_editorial_expansion_and_omission_brackets():
    raw = "θ(εο)ς <και> {α}β"
    out = normalize_leiden_diplomatic(raw)
    assert out == "ΘΣΑΒ"


def test_diaeresis_and_high_stop_preserved():
    raw = "ϊηϲου· ουκʼ"
    out = normalize_leiden_diplomatic(raw)
    assert out == f"Ι{COMBINING_DIAERESIS}ΗΣΟΥ{HIGH_STOP}ΟΥΚʼ"


def test_strip_to_base_letters_and_validate_alphabet():
    rich = normalize_leiden_diplomatic("[εν] θ\u0304\u0323ς\u0304 ϊηϲου· .3")
    assert validate_alphabet([rich]) == {}
    assert strip_to_base_letters(rich) == "ΘΣΙΗΣΟΥ"


def test_fold_visual_homoglyphs_to_greek():
    # Latin + Cyrillic lookalikes map cleanly to uppercase Greek
    assert fold_visual_homoglyphs_to_greek("ABCEHIKMNOPTXYZ") == "ΑΒΣΕΗΙΚΜΝΟΡΤΧΥΖ"
    assert fold_visual_homoglyphs_to_greek("АВГДЕКМНОПРСТФХ") == "ΑΒΓΔΕΚΜΗΟΠΡΣΤΦΧ"
    assert fold_visual_homoglyphs_to_greek("C", use_lunate_sigma=True) == "Ϲ"
