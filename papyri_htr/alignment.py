"""Semi-automated line-to-transcription aligner for papyrus pages.

Matches segmented Kraken baseline detections (from ``blla.mlmodel``) against
line-numbered diplomatic transcriptions extracted from EpiDoc or INTF TEI XML.

Supports two alignment strategies:
1. ``order_based``: Column-aware reading-order sort + 1-to-1 line zipping when
   no draft OCR predictions exist yet (flags pages where detected line count
   deviates from XML line count).
2. ``ocr_guided``: Monotonic dynamic-programming (Needleman-Wunsch) alignment
   comparing draft OCR hypotheses from a Stage A warm-start model against the
   diplomatic XML lines using base-letter similarity. Gracefully handles
   missing lines, broken papyrus fragments, and spurious fiber detections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from typing import Callable, Sequence

from PIL import Image

from ._levenshtein import normalized_similarity

from .normalization import NormalizationConfig, strip_to_base_letters
from .xml_parsers import (
    PageDocument,
    PageLine,
    TranscriptionLine,
    detect_tei_format,
    parse_tei_diplomatic_xml,
    read_pagexml,
    write_altoxml,
    write_pagexml,
)


@dataclass
class AlignmentReport:
    """Summary statistics from aligning detected image lines to XML lines."""

    total_detected_lines: int
    total_xml_lines: int
    aligned_count: int
    flagged_for_review: int
    mean_similarity: float
    method: str


def _line_y_center(line: PageLine) -> float:
    pts = line.baseline or line.boundary
    if not pts:
        return 0.0
    return sum(p[1] for p in pts) / len(pts)


def _line_x_bounds(line: PageLine) -> tuple[int, int]:
    pts = line.baseline or line.boundary
    if not pts:
        return (0, 0)
    xs = [p[0] for p in pts]
    return (min(xs), max(xs))


def sort_lines_reading_order(
    lines: Sequence[PageLine],
    *,
    column_overlap_threshold: float = 0.25,
) -> list[PageLine]:
    """Sort segmented lines into left-to-right column, top-to-bottom reading order.

    Early Christian papyrus codices (e.g., P45, P46, P66, P75) are mostly single-column,
    while some rolls/codices (e.g., Oxyrhynchus literary rolls) have 2+ columns.
    """
    if not lines:
        return []

    # Group lines into horizontal columns by x-interval overlap
    columns: list[dict[str, object]] = []
    # Process widest lines first so column spans stabilize quickly
    indexed = sorted(
        lines,
        key=lambda ln: (_line_x_bounds(ln)[0], _line_y_center(ln)),
    )

    for ln in indexed:
        x0, x1 = _line_x_bounds(ln)
        width = max(1, x1 - x0)
        placed = False
        for col in columns:
            cx0, cx1 = int(col["x0"]), int(col["x1"])
            overlap = max(0, min(x1, cx1) - max(x0, cx0))
            min_w = max(1, min(width, cx1 - cx0))
            if (overlap / min_w) >= column_overlap_threshold:
                col["lines"].append(ln)
                col["x0"] = min(cx0, x0)
                col["x1"] = max(cx1, x1)
                placed = True
                break
        if not placed:
            columns.append({"x0": x0, "x1": x1, "lines": [ln]})

    # Sort columns left-to-right, and lines top-to-bottom within each column
    columns.sort(key=lambda c: int(c["x0"]))
    ordered: list[PageLine] = []
    for col_idx, col in enumerate(columns, start=1):
        col_lines: list[PageLine] = sorted(col["lines"], key=_line_y_center)
        for ln in col_lines:
            ln.region_id = f"col_{col_idx}"
            ordered.append(ln)
    return ordered


def _base_similarity(a: str, b: str) -> float:
    """Normalized similarity in [0, 1] on stripped base Greek letters."""
    sa = strip_to_base_letters(a)
    sb = strip_to_base_letters(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(normalized_similarity(sa, sb))


def _align_single_stream(
    ordered: Sequence[PageLine],
    xml_lines: Sequence[TranscriptionLine],
    *,
    review_similarity_threshold: float,
    gap_penalty: float,
) -> tuple[list[PageLine], AlignmentReport]:
    """Align an already-ordered sequence of ``PageLine`` objects to ``TranscriptionLine`` items."""
    n_det = len(ordered)
    n_xml = len(xml_lines)
    has_draft = any(bool(strip_to_base_letters(ln.text)) for ln in ordered)

    if not has_draft or n_det == 0 or n_xml == 0:
        aligned: list[PageLine] = []
        count_mismatch = n_det != n_xml
        paired = min(n_det, n_xml)
        for idx in range(paired):
            ln = ordered[idx]
            gt = xml_lines[idx]
            ln.text = gt.normalized_text
            ln.xml_line_number = gt.line_number
            ln.alignment_score = 1.0 if not count_mismatch else 0.5
            ln.needs_review = count_mismatch
            aligned.append(ln)

        for idx in range(paired, n_det):
            ln = ordered[idx]
            ln.text = ""
            ln.alignment_score = 0.0
            ln.needs_review = True
            aligned.append(ln)

        flagged = sum(1 for ln in aligned if ln.needs_review)
        report = AlignmentReport(
            total_detected_lines=n_det,
            total_xml_lines=n_xml,
            aligned_count=paired,
            flagged_for_review=flagged,
            mean_similarity=(1.0 if (paired and not count_mismatch) else 0.5 if paired else 0.0),
            method="order_based",
        )
        return aligned, report

    # Monotonic Needleman-Wunsch DP alignment maximizing total similarity - gap_penalty
    sim_matrix = [
        [_base_similarity(ordered[i].text, xml_lines[j].normalized_text) for j in range(n_xml)]
        for i in range(n_det)
    ]

    dp = [[0.0] * (n_xml + 1) for _ in range(n_det + 1)]
    back = [[0] * (n_xml + 1) for _ in range(n_det + 1)]  # 0=diag, 1=up(skip det), 2=left(skip xml)

    for i in range(1, n_det + 1):
        dp[i][0] = dp[i - 1][0] - gap_penalty
        back[i][0] = 1
    for j in range(1, n_xml + 1):
        dp[0][j] = dp[0][j - 1] - gap_penalty
        back[0][j] = 2

    for i in range(1, n_det + 1):
        for j in range(1, n_xml + 1):
            match_score = dp[i - 1][j - 1] + sim_matrix[i - 1][j - 1]
            skip_det = dp[i - 1][j] - gap_penalty
            skip_xml = dp[i][j - 1] - gap_penalty
            if match_score >= skip_det and match_score >= skip_xml:
                dp[i][j] = match_score
                back[i][j] = 0
            elif skip_det >= skip_xml:
                dp[i][j] = skip_det
                back[i][j] = 1
            else:
                dp[i][j] = skip_xml
                back[i][j] = 2

    i, j = n_det, n_xml
    det_to_xml: dict[int, tuple[int, float]] = {}
    while i > 0 or j > 0:
        move = back[i][j]
        if move == 0 and i > 0 and j > 0:
            det_to_xml[i - 1] = (j - 1, sim_matrix[i - 1][j - 1])
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            i -= 1
        else:
            j -= 1

    aligned_lines: list[PageLine] = []
    sims: list[float] = []
    for idx, ln in enumerate(ordered):
        if idx in det_to_xml:
            xml_idx, score = det_to_xml[idx]
            gt = xml_lines[xml_idx]
            ln.text = gt.normalized_text
            ln.xml_line_number = gt.line_number
            ln.alignment_score = score
            ln.needs_review = score < review_similarity_threshold
            sims.append(score)
        else:
            ln.alignment_score = 0.0
            ln.needs_review = True
        aligned_lines.append(ln)

    flagged = sum(1 for ln in aligned_lines if ln.needs_review)
    mean_sim = sum(sims) / len(sims) if sims else 0.0
    report = AlignmentReport(
        total_detected_lines=n_det,
        total_xml_lines=n_xml,
        aligned_count=len(sims),
        flagged_for_review=flagged,
        mean_similarity=mean_sim,
        method="ocr_guided",
    )
    return aligned_lines, report


def align_lines_to_transcription(
    detected_lines: Sequence[PageLine],
    xml_lines: Sequence[TranscriptionLine],
    *,
    draft_ocr_texts: Sequence[str] | None = None,
    review_similarity_threshold: float = 0.65,
    gap_penalty: float = 0.25,
    column_aware: bool = True,
) -> tuple[list[PageLine], AlignmentReport]:
    """Align segmented ``PageLine`` objects to ``TranscriptionLine`` ground truth.

    Parameters
    ----------
    detected_lines:
        Baselines/polygons returned by Kraken ``blla`` (will be sorted into reading order).
    xml_lines:
        Line-numbered diplomatic transcriptions for the corresponding page/column.
    draft_ocr_texts:
        Optional draft OCR strings (one per ``detected_lines`` *before* sorting, or
        stored directly in ``PageLine.text``) produced by a Stage A warm-start model.
        When provided, runs monotonic dynamic-programming alignment.
    review_similarity_threshold:
        Aligned pairs scoring below this similarity are marked ``needs_review=True``
        so the user can quickly inspect them in the Colab review widget.
    gap_penalty:
        Skip penalty for unmatched detected lines or missing XML lines in DP alignment.
    column_aware:
        When True and both the detected spatial columns and XML ``column_id`` values
        have matching column counts >= 2, aligns each column independently so a gap
        in one column never shifts lines across column boundaries.
    """
    working_lines: list[PageLine] = []
    for i, ln in enumerate(detected_lines):
        draft = draft_ocr_texts[i] if (draft_ocr_texts is not None and i < len(draft_ocr_texts)) else ln.text
        working_lines.append(
            PageLine(
                line_id=ln.line_id,
                baseline=list(ln.baseline),
                boundary=list(ln.boundary),
                text=draft,
                confidence=ln.confidence,
                region_id=ln.region_id,
            )
        )

    ordered = sort_lines_reading_order(working_lines)
    if not column_aware or not ordered or not xml_lines:
        return _align_single_stream(
            ordered,
            xml_lines,
            review_similarity_threshold=review_similarity_threshold,
            gap_penalty=gap_penalty,
        )

    xml_col_order = list(dict.fromkeys(ln.column_id for ln in xml_lines))
    det_col_order = list(dict.fromkeys(ln.region_id for ln in ordered))
    if len(xml_col_order) >= 2 and len(xml_col_order) == len(det_col_order):
        det_by_col: dict[str, list[PageLine]] = {cid: [] for cid in det_col_order}
        for ln in ordered:
            det_by_col[ln.region_id].append(ln)

        xml_by_col: dict[str, list[TranscriptionLine]] = {cid: [] for cid in xml_col_order}
        for xln in xml_lines:
            xml_by_col[xln.column_id].append(xln)

        all_aligned: list[PageLine] = []
        total_aligned = 0
        total_flagged = 0
        weighted_sim = 0.0
        methods: set[str] = set()

        for det_cid, xml_cid in zip(det_col_order, xml_col_order):
            col_aligned, col_rep = _align_single_stream(
                det_by_col[det_cid],
                xml_by_col[xml_cid],
                review_similarity_threshold=review_similarity_threshold,
                gap_penalty=gap_penalty,
            )
            all_aligned.extend(col_aligned)
            total_aligned += col_rep.aligned_count
            total_flagged += col_rep.flagged_for_review
            weighted_sim += col_rep.mean_similarity * col_rep.aligned_count
            methods.add(col_rep.method)

        base_method = "ocr_guided" if "ocr_guided" in methods else "order_based"
        method = f"column_{base_method}"
        agg_report = AlignmentReport(
            total_detected_lines=len(ordered),
            total_xml_lines=len(xml_lines),
            aligned_count=total_aligned,
            flagged_for_review=total_flagged,
            mean_similarity=(weighted_sim / total_aligned) if total_aligned else 0.0,
            method=method,
        )
        return all_aligned, agg_report

    return _align_single_stream(
        ordered,
        xml_lines,
        review_similarity_threshold=review_similarity_threshold,
        gap_penalty=gap_penalty,
    )


def filter_aligned_lines(
    lines: Sequence[PageLine],
    *,
    min_similarity: float = 0.65,
    drop_flagged: bool = True,
) -> list[PageLine]:
    """Keep high-confidence non-empty aligned lines (for hands-free Stage A auto-alignment)."""
    kept: list[PageLine] = []
    for ln in lines:
        if not (ln.text or "").strip():
            continue
        if drop_flagged and ln.needs_review:
            continue
        if ln.alignment_score is not None and ln.alignment_score < min_similarity:
            continue
        kept.append(ln)
    return kept


@dataclass
class BatchAlignmentEntry:
    """Per-folio summary generated by ``batch_align_directory``."""

    manuscript_id: str
    folio_id: str
    image_path: str
    tei_xml_path: str
    pagexml_path: str | None
    altoxml_path: str | None
    total_detected_lines: int
    total_xml_lines: int
    aligned_count: int
    kept_count: int
    flagged_for_review: int
    mean_similarity: float
    method: str
    status: str
    error: str = ""


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def batch_align_directory(
    images_dir: str | Path,
    tei_dir: str | Path,
    pagexml_out_dir: str | Path,
    altoxml_out_dir: str | Path | None = None,
    *,
    xml_format: str = "auto",
    config: NormalizationConfig | None = None,
    draft_model_path: str | Path | None = None,
    device: str = "cuda:0",
    review_similarity_threshold: float = 0.65,
    min_similarity_keep: float | None = None,
    drop_flagged: bool = False,
    min_kept_lines: int = 1,
    skip_existing: bool = True,
    segment_fn: Callable[[Image.Image], list[PageLine]] | None = None,
) -> list[BatchAlignmentEntry]:
    """Batch-segment and align 1-to-1 ``<stem>.{jpg,png,tif}`` + ``<stem>.xml`` pairs.

    Writes Kraken/eScriptorium PAGE XML (+ sibling image copies), optional ALTO XML,
    and ``review_queue.json`` sorted by ``flagged_for_review`` descending.
    """
    img_dir = Path(images_dir)
    xml_dir = Path(tei_dir)
    page_dir = Path(pagexml_out_dir)
    alto_dir = Path(altoxml_out_dir) if altoxml_out_dir is not None else None

    page_dir.mkdir(parents=True, exist_ok=True)
    if alto_dir is not None:
        alto_dir.mkdir(parents=True, exist_ok=True)

    if config is None:
        config = NormalizationConfig()

    queue_path = page_dir / "review_queue.json"
    prior_entries_by_folio: dict[str, dict[str, object]] = {}
    if queue_path.exists():
        try:
            prior_data = json.loads(queue_path.read_text(encoding="utf-8"))
            for item in prior_data.get("folios", []):
                if isinstance(item, dict) and item.get("folio_id"):
                    prior_entries_by_folio[str(item["folio_id"])] = item
        except Exception:
            pass

    image_files = sorted(
        (p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
        key=lambda p: p.stem,
    )

    draft_predict = None
    blla_mod = None
    if segment_fn is None:
        from kraken import blla  # type: ignore

        from .kraken_utils import load_kraken_recognizer

        blla_mod = blla
        if draft_model_path is not None and Path(draft_model_path).exists():
            draft_predict = load_kraken_recognizer(draft_model_path, device=device)

    entries: list[BatchAlignmentEntry] = []

    for img_path in image_files:
        stem = img_path.stem
        tei_path = xml_dir / f"{stem}.xml"
        if not tei_path.exists():
            continue

        ms_id = stem.split("_")[0]
        out_pagexml = page_dir / f"{stem}.xml"
        out_altoxml = (alto_dir / f"{stem}.xml") if alto_dir is not None else None
        target_img = page_dir / img_path.name

        if skip_existing and out_pagexml.exists() and target_img.exists():
            try:
                existing_doc = read_pagexml(out_pagexml)
                prev = prior_entries_by_folio.get(stem, {})
                entries.append(
                    BatchAlignmentEntry(
                        manuscript_id=ms_id,
                        folio_id=stem,
                        image_path=str(img_path),
                        tei_xml_path=str(tei_path),
                        pagexml_path=str(out_pagexml),
                        altoxml_path=str(out_altoxml) if (out_altoxml and out_altoxml.exists()) else None,
                        total_detected_lines=int(prev.get("total_detected_lines", len(existing_doc.lines))),
                        total_xml_lines=int(prev.get("total_xml_lines", len(existing_doc.lines))),
                        aligned_count=int(prev.get("aligned_count", len(existing_doc.lines))),
                        kept_count=len(existing_doc.lines),
                        flagged_for_review=int(prev.get("flagged_for_review", 0)),
                        mean_similarity=float(prev.get("mean_similarity", 1.0)),
                        method=str(prev.get("method", "existing")),
                        status="skipped_existing",
                    )
                )
                continue
            except Exception:
                pass

        try:
            fmt = detect_tei_format(tei_path) if xml_format == "auto" else xml_format
            xml_lines = parse_tei_diplomatic_xml(
                tei_path,
                config=config,
                manuscript_id=ms_id,
                source_format=fmt,
            )

            with Image.open(img_path) as raw_im:
                im = raw_im.convert("RGB")

            if segment_fn is not None:
                detected = segment_fn(im)
            else:
                seg = blla_mod.segment(im, device=device)
                if draft_predict is not None:
                    preds = draft_predict(im, seg)
                    detected = [
                        PageLine(
                            line_id=f"l{i + 1:03d}",
                            baseline=[(int(x), int(y)) for x, y in (r.baseline or [])],
                            boundary=[(int(x), int(y)) for x, y in (r.boundary or [])],
                            text=r.prediction or "",
                        )
                        for i, r in enumerate(preds)
                    ]
                else:
                    detected = [
                        PageLine(
                            line_id=f"l{i + 1:03d}",
                            baseline=[(int(x), int(y)) for x, y in (ln.baseline or [])],
                            boundary=[(int(x), int(y)) for x, y in (ln.boundary or [])],
                        )
                        for i, ln in enumerate(seg.lines)
                    ]

            aligned_lines, report = align_lines_to_transcription(
                detected,
                xml_lines,
                review_similarity_threshold=review_similarity_threshold,
            )

            if min_similarity_keep is not None or drop_flagged:
                thresh = min_similarity_keep if min_similarity_keep is not None else 0.0
                final_lines = filter_aligned_lines(
                    aligned_lines,
                    min_similarity=thresh,
                    drop_flagged=drop_flagged,
                )
            else:
                final_lines = aligned_lines

            if len(final_lines) < min_kept_lines:
                entries.append(
                    BatchAlignmentEntry(
                        manuscript_id=ms_id,
                        folio_id=stem,
                        image_path=str(img_path),
                        tei_xml_path=str(tei_path),
                        pagexml_path=None,
                        altoxml_path=None,
                        total_detected_lines=report.total_detected_lines,
                        total_xml_lines=report.total_xml_lines,
                        aligned_count=report.aligned_count,
                        kept_count=len(final_lines),
                        flagged_for_review=report.flagged_for_review,
                        mean_similarity=report.mean_similarity,
                        method=report.method,
                        status="dropped_low_lines",
                    )
                )
                continue

            page_doc = PageDocument(
                image_filename=img_path.name,
                image_width=im.width,
                image_height=im.height,
                lines=final_lines,
                manuscript_id=ms_id,
                folio_id=stem,
            )
            if not target_img.exists():
                shutil.copy2(img_path, target_img)
            write_pagexml(page_doc, out_pagexml)
            if out_altoxml is not None:
                write_altoxml(page_doc, out_altoxml)

            entries.append(
                BatchAlignmentEntry(
                    manuscript_id=ms_id,
                    folio_id=stem,
                    image_path=str(img_path),
                    tei_xml_path=str(tei_path),
                    pagexml_path=str(out_pagexml),
                    altoxml_path=str(out_altoxml) if out_altoxml is not None else None,
                    total_detected_lines=report.total_detected_lines,
                    total_xml_lines=report.total_xml_lines,
                    aligned_count=report.aligned_count,
                    kept_count=len(final_lines),
                    flagged_for_review=report.flagged_for_review,
                    mean_similarity=report.mean_similarity,
                    method=report.method,
                    status="aligned",
                )
            )
        except Exception as exc:
            entries.append(
                BatchAlignmentEntry(
                    manuscript_id=ms_id,
                    folio_id=stem,
                    image_path=str(img_path),
                    tei_xml_path=str(tei_path),
                    pagexml_path=None,
                    altoxml_path=None,
                    total_detected_lines=0,
                    total_xml_lines=0,
                    aligned_count=0,
                    kept_count=0,
                    flagged_for_review=0,
                    mean_similarity=0.0,
                    method="error",
                    status="error",
                    error=str(exc),
                )
            )

    sorted_entries = sorted(
        entries,
        key=lambda e: (-e.flagged_for_review, e.manuscript_id, e.folio_id),
    )
    queue_payload = {
        "total_folios": len(sorted_entries),
        "aligned_or_existing": sum(1 for e in sorted_entries if e.pagexml_path is not None),
        "total_flagged_lines": sum(e.flagged_for_review for e in sorted_entries),
        "folios": [asdict(e) for e in sorted_entries],
    }
    queue_path.write_text(json.dumps(queue_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return sorted_entries

