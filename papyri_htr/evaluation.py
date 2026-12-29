"""Dual-CER evaluation and per-category papyrological error diagnostics.

Reports:
1. Full Rich-Diplomatic CER (NFD codepoints — penalizes letter, overline,
   underdot, diaeresis, stop, lacuna, and trace errors equally).
2. Base-Letter-Only CER (strips combining marks, punctuation, lacunae, and
   traces to isolate true Greek letter recognition accuracy from subjective
   editorial underdot/damage ambiguity).
3. Per-category detection metrics (Precision / Recall / F1) for:
   - Nomina sacra overlines (U+0304)
   - Uncertain-letter underdots (U+0323)
   - Diaeresis/trema (U+0308)
   - Physical lacuna markers (…)
   - Illegible ink trace dots (.)
   - Scribal punctuation (·, ʼ)
4. Top character confusion pairs (e.g. Ε↔Θ, Α↔Δ↔Λ, Ι↔Τ, Π↔ΤΙ).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import unicodedata
from typing import Sequence

from ._levenshtein import edit_opcodes, levenshtein_distance

from .normalization import (
    APOSTROPHE,
    COMBINING_DIAERESIS,
    COMBINING_OVERLINE,
    COMBINING_UNDERDOT,
    HIGH_STOP,
    ILLEGIBLE_TRACE,
    LACUNA_MARKER,
    NormalizationConfig,
    normalize_leiden_diplomatic,
    strip_to_base_letters,
    validate_alphabet,
)


@dataclass
class TokenCategoryMetric:
    """Count-based precision/recall/F1 for a specific diacritic or Leiden symbol."""

    name: str
    gt_count: int
    pred_count: int
    matched_count: int

    @property
    def precision(self) -> float:
        return self.matched_count / self.pred_count if self.pred_count > 0 else 1.0

    @property
    def recall(self) -> float:
        return self.matched_count / self.gt_count if self.gt_count > 0 else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


@dataclass
class DualCERReport:
    """Comprehensive evaluation report for a split (seen-hands or unseen-hands)."""

    split_name: str
    num_lines: int
    full_diplomatic_cer_nfd: float
    full_diplomatic_cer_nfc: float
    base_letter_cer: float
    exact_line_match_rate: float
    base_exact_line_match_rate: float
    total_gt_chars_nfd: int
    total_gt_base_letters: int
    category_metrics: dict[str, TokenCategoryMetric] = field(default_factory=dict)
    top_confusions: list[tuple[str, str, int]] = field(default_factory=list)
    out_of_alphabet_chars: dict[str, int] = field(default_factory=dict)

    def to_markdown(self) -> str:
        full_acc = max(0.0, (1.0 - self.full_diplomatic_cer_nfd) * 100)
        base_acc = max(0.0, (1.0 - self.base_letter_cer) * 100)
        ooa_total = sum(self.out_of_alphabet_chars.values())
        ooa_summary = (
            "0 (100% Greek Leiden compliant)"
            if ooa_total == 0
            else f"{ooa_total} ({', '.join(f'{repr(k)}:{v}' for k, v in sorted(self.out_of_alphabet_chars.items())[:8])})"
        )
        lines = [
            f"### Evaluation Report: `{self.split_name}` ({self.num_lines} lines)",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| **Full Rich-Diplomatic Accuracy (100% - CER NFD)** | **{full_acc:.2f}%** |",
            f"| **Full Rich-Diplomatic CER (NFD)** | **{self.full_diplomatic_cer_nfd * 100:.2f}%** |",
            f"| Full Rich-Diplomatic CER (NFC) | {self.full_diplomatic_cer_nfc * 100:.2f}% |",
            f"| **Base-Letter-Only Accuracy (24 Greek letters)** | **{base_acc:.2f}%** |",
            f"| **Base-Letter-Only CER (24 Greek letters)** | **{self.base_letter_cer * 100:.2f}%** |",
            f"| Exact Line Match (Full Diplomatic) | {self.exact_line_match_rate * 100:.2f}% |",
            f"| Exact Line Match (Base Letters) | {self.base_exact_line_match_rate * 100:.2f}% |",
            f"| Out-of-Alphabet Predicted Chars (raw) | {ooa_summary} |",
            f"| Ground-Truth Chars (NFD / Base) | {self.total_gt_chars_nfd} / {self.total_gt_base_letters} |",
            "",
            "#### Per-Category Leiden & Scribal Mark Breakdown",
            "",
            "| Category | GT Count | Pred Count | Precision | Recall | F1 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cat in self.category_metrics.values():
            lines.append(
                f"| {cat.name} | {cat.gt_count} | {cat.pred_count} | "
                f"{cat.precision * 100:.1f}% | {cat.recall * 100:.1f}% | {cat.f1 * 100:.1f}% |"
            )

        if self.top_confusions:
            lines.extend(
                [
                    "",
                    "#### Top Character Substitutions (GT → Pred)",
                    "",
                    "| GT | Pred | Count |",
                    "| :---: | :---: | ---: |",
                ]
            )
            for gt_ch, pr_ch, cnt in self.top_confusions:
                lines.append(f"| `{gt_ch}` | `{pr_ch}` | {cnt} |")

        return "\n".join(lines)


def _count_aligned_matches(gt: str, pred: str, target_chars: set[str]) -> tuple[int, int, int]:
    """Return (gt_count, pred_count, aligned_matched_count) via Levenshtein editops."""
    gt_cnt = sum(1 for c in gt if c in target_chars)
    pred_cnt = sum(1 for c in pred if c in target_chars)

    # Identify matched positions using opcodes
    matched = 0
    for tag, i1, i2, j1, j2 in edit_opcodes(gt, pred):
        if tag == "equal":
            for c in gt[i1:i2]:
                if c in target_chars:
                    matched += 1
    return gt_cnt, pred_cnt, matched


def evaluate_predictions(
    ground_truths: Sequence[str],
    predictions: Sequence[str],
    *,
    split_name: str = "evaluation",
    config: NormalizationConfig | None = None,
    top_k_confusions: int = 12,
) -> DualCERReport:
    """Compute Dual-CER and per-category papyrological metrics."""
    if len(ground_truths) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(ground_truths)} ground_truths vs {len(predictions)} predictions"
        )
    if config is None:
        config = NormalizationConfig()

    n = len(ground_truths)
    if n == 0:
        return DualCERReport(
            split_name=split_name,
            num_lines=0,
            full_diplomatic_cer_nfd=0.0,
            full_diplomatic_cer_nfc=0.0,
            base_letter_cer=0.0,
            exact_line_match_rate=0.0,
            base_exact_line_match_rate=0.0,
            total_gt_chars_nfd=0,
            total_gt_base_letters=0,
        )

    total_edits_nfd = 0
    total_chars_nfd = 0
    total_edits_nfc = 0
    total_chars_nfc = 0
    total_edits_base = 0
    total_chars_base = 0
    exact_full = 0
    exact_base = 0

    categories: dict[str, set[str]] = {
        "overlines": {COMBINING_OVERLINE},
        "underdots": {COMBINING_UNDERDOT},
        "diaeresis": {COMBINING_DIAERESIS},
        "lacunae": {LACUNA_MARKER},
        "illegible_traces": {ILLEGIBLE_TRACE},
        "scribal_punctuation": {HIGH_STOP, APOSTROPHE},
    }
    cat_totals = {k: [0, 0, 0] for k in categories}
    confusions: Counter[tuple[str, str]] = Counter()
    ooa_chars: Counter[str] = Counter()

    for raw_gt, raw_pred in zip(ground_truths, predictions):
        for ch, cnt in validate_alphabet([raw_pred], config=config).items():
            ooa_chars[ch] += cnt

        gt_nfd = normalize_leiden_diplomatic(raw_gt, config=config, is_plain_leiden=False)
        pred_nfd = normalize_leiden_diplomatic(raw_pred, config=config, is_plain_leiden=False)

        gt_nfc = unicodedata.normalize("NFC", gt_nfd)
        pred_nfc = unicodedata.normalize("NFC", pred_nfd)

        gt_base = strip_to_base_letters(gt_nfd, use_lunate_sigma=config.use_lunate_sigma)
        pred_base = strip_to_base_letters(pred_nfd, use_lunate_sigma=config.use_lunate_sigma)

        total_edits_nfd += levenshtein_distance(gt_nfd, pred_nfd)
        total_chars_nfd += len(gt_nfd)

        total_edits_nfc += levenshtein_distance(gt_nfc, pred_nfc)
        total_chars_nfc += len(gt_nfc)

        total_edits_base += levenshtein_distance(gt_base, pred_base)
        total_chars_base += len(gt_base)

        if gt_nfd == pred_nfd:
            exact_full += 1
        if gt_base == pred_base:
            exact_base += 1

        # Category matching
        for cname, charset in categories.items():
            g_c, p_c, m_c = _count_aligned_matches(gt_nfd, pred_nfd, charset)
            cat_totals[cname][0] += g_c
            cat_totals[cname][1] += p_c
            cat_totals[cname][2] += m_c

        # Track base-letter substitutions for paleographic confusion analysis
        for op, i1, i2, j1, j2 in edit_opcodes(gt_base, pred_base):
            if op == "replace":
                seg_gt = gt_base[i1:i2]
                seg_pr = pred_base[j1:j2]
                if len(seg_gt) == len(seg_pr):
                    for a, b in zip(seg_gt, seg_pr):
                        confusions[(a, b)] += 1
                else:
                    confusions[(seg_gt, seg_pr)] += 1

    cat_metrics = {
        cname: TokenCategoryMetric(
            name=cname,
            gt_count=vals[0],
            pred_count=vals[1],
            matched_count=vals[2],
        )
        for cname, vals in cat_totals.items()
    }

    top_conf = [(a, b, cnt) for (a, b), cnt in confusions.most_common(top_k_confusions)]

    return DualCERReport(
        split_name=split_name,
        num_lines=n,
        full_diplomatic_cer_nfd=(total_edits_nfd / total_chars_nfd) if total_chars_nfd else 0.0,
        full_diplomatic_cer_nfc=(total_edits_nfc / total_chars_nfc) if total_chars_nfc else 0.0,
        base_letter_cer=(total_edits_base / total_chars_base) if total_chars_base else 0.0,
        exact_line_match_rate=exact_full / n,
        base_exact_line_match_rate=exact_base / n,
        total_gt_chars_nfd=total_chars_nfd,
        total_gt_base_letters=total_chars_base,
        category_metrics=cat_metrics,
        top_confusions=top_conf,
        out_of_alphabet_chars=dict(ooa_chars),
    )
