"""XML parsers and exporters for EpiDoc, INTF/NTVMR, PAGE XML, and ALTO XML.

Supports:
- Input transcriptions:
  * EpiDoc TEI XML (Papyri.info / idp.data / DCLP)
  * INTF / NTVMR / IGNTP TEI XML (New Testament papyri such as P45, P46, P66, P75)
- Kraken & eScriptorium ground-truth / layout interchange:
  * PAGE XML (2019-07-15) read & write
  * ALTO XML (v4) read & write
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import unescape
from pathlib import Path
import re
from typing import Iterable, Sequence
from xml.etree import ElementTree as ET

from .normalization import (
    COMBINING_DIAERESIS,
    COMBINING_OVERLINE,
    COMBINING_UNDERDOT,
    HIGH_STOP,
    ILLEGIBLE_TRACE,
    LACUNA_MARKER,
    NormalizationConfig,
    normalize_leiden_diplomatic,
)

PAGEXML_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
ALTO_NS = "http://www.loc.gov/standards/alto/ns-v4#"
TEI_NS = "http://www.tei-c.org/ns/1.0"


@dataclass
class TranscriptionLine:
    """A single diplomatic line extracted from EpiDoc or INTF TEI XML."""

    line_number: str
    raw_text: str
    normalized_text: str
    page_id: str = "1"
    column_id: str = "1"
    manuscript_id: str = ""
    source_format: str = "epidoc"


@dataclass
class PageLine:
    """A segmented image line with baseline, polygon, and transcription."""

    line_id: str
    baseline: list[tuple[int, int]]
    boundary: list[tuple[int, int]]
    text: str = ""
    confidence: float | None = None
    region_id: str = "r1"
    alignment_score: float | None = None
    needs_review: bool = False
    xml_line_number: str | None = None


@dataclass
class PageDocument:
    """A page/folio with image metadata and segmented/transcribed lines."""

    image_filename: str
    image_width: int
    image_height: int
    lines: list[PageLine] = field(default_factory=list)
    manuscript_id: str = ""
    folio_id: str = ""


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _apply_mark_to_greek(text: str, mark: str) -> str:
    """Attach a combining mark to every alphabetic (Greek) character in ``text``."""
    out: list[str] = []
    for ch in text:
        out.append(ch)
        if ch.isalpha():
            out.append(mark)
    return "".join(out)


def _extract_tei_stream(
    elem: ET.Element,
    *,
    lines_out: list[dict[str, str]],
    state: dict[str, object],
    config: NormalizationConfig,
) -> None:
    """Recursively traverse EpiDoc / INTF TEI XML into line-segmented diplomatic streams."""
    tag = _local_name(elem.tag)

    # Skip pure editorial metadata / notes / apparatus / expansions / normalizations / headers
    if tag in {"note", "teiHeader", "front", "back", "ex", "reg", "corr", "fw", "head"}:
        return

    # EpiDoc <div type="textpart" n="r|v|..." subtype="side|page|folio|fragment|column|col">
    if tag == "div" and (elem.attrib.get("type") or "").lower() == "textpart":
        subtype = (elem.attrib.get("subtype") or "").lower()
        n_attr = (elem.attrib.get("n") or "").strip()
        n_low = n_attr.lower()
        if subtype in {"column", "col"} and n_attr:
            if state["started"]:
                lines_out.append(
                    {
                        "page_id": str(state["page_id"]),
                        "column_id": str(state["column_id"]),
                        "line_number": str(state["line_number"]),
                        "raw": "".join(state["buf"]),
                    }
                )
                state["started"] = False
            state["buf"] = []
            state["column_id"] = n_attr
        elif (
            subtype in {"side", "page", "folio", "fragment"}
            or n_low in {"r", "v", "recto", "verso", "front", "back", "a", "b"}
        ):
            if state["started"]:
                lines_out.append(
                    {
                        "page_id": str(state["page_id"]),
                        "column_id": str(state["column_id"]),
                        "line_number": str(state["line_number"]),
                        "raw": "".join(state["buf"]),
                    }
                )
                state["started"] = False
            state["buf"] = []
            if n_low in {"r", "recto", "front", "a"}:
                state["page_id"] = "r"
            elif n_low in {"v", "verso", "back", "b"}:
                state["page_id"] = "v"
            elif subtype == "fragment" and n_attr:
                state["page_id"] = f"fr{n_attr}"
            elif n_attr:
                state["page_id"] = n_attr
            state["column_id"] = "1"
        elif subtype == "col" and n_attr:
            state["column_id"] = n_attr
        # Continue traversing inside the textpart div
        for child in elem:
            _extract_tei_stream(child, lines_out=lines_out, state=state, config=config)
        return

    # Skip editorial deletions that represent text no longer on the papyrus unless erasure
    if tag == "del":
        rend = (elem.attrib.get("rend") or "").lower()
        if "erasure" in rend and config.keep_lacuna_marker:
            state["buf"].append(LACUNA_MARKER)
        return

    # Page / column breaks (flush current line BEFORE advancing page_id / column_id)
    if tag == "pb":
        if state["started"]:
            lines_out.append(
                {
                    "page_id": str(state["page_id"]),
                    "column_id": str(state["column_id"]),
                    "line_number": str(state["line_number"]),
                    "raw": "".join(state["buf"]),
                }
            )
            state["started"] = False
        state["buf"] = []
        state["page_id"] = elem.attrib.get("n") or elem.attrib.get("xml:id") or str(state["page_id"])
        state["column_id"] = "1"
        return

    if tag == "cb":
        if state["started"]:
            lines_out.append(
                {
                    "page_id": str(state["page_id"]),
                    "column_id": str(state["column_id"]),
                    "line_number": str(state["line_number"]),
                    "raw": "".join(state["buf"]),
                }
            )
            state["started"] = False
        state["buf"] = []
        state["column_id"] = elem.attrib.get("n") or str(state["column_id"])
        return

    # Line break starts a new diplomatic line
    if tag == "lb":
        if state["started"]:
            lines_out.append(
                {
                    "page_id": str(state["page_id"]),
                    "column_id": str(state["column_id"]),
                    "line_number": str(state["line_number"]),
                    "raw": "".join(state["buf"]),
                }
            )
            state["buf"] = []
        elif not "".join(state["buf"]).strip():
            state["buf"] = []
        state["started"] = True
        state["line_number"] = elem.attrib.get("n") or str(len(lines_out) + 1)
        return

    # Supplied editorial restorations inside physical lacunae -> NEVER emit supplied letters!
    if tag == "supplied":
        reason = (elem.attrib.get("reason") or "lost").lower()
        if reason in {"lost", "lacuna", "undefined", "unspecified", "illegible", ""}:
            if config.keep_lacuna_marker:
                state["buf"].append(LACUNA_MARKER)
        # If reason == "omitted" (editor thinks scribe forgot it), emit nothing (not on papyrus)
        return

    # Explicit physical gaps or illegible ink traces
    if tag == "gap":
        reason = (elem.attrib.get("reason") or "lost").lower()
        unit = (elem.attrib.get("unit") or "character").lower()
        qty_raw = elem.attrib.get("quantity") or elem.attrib.get("atLeast") or "1"
        try:
            qty = max(1, int(float(qty_raw)))
        except ValueError:
            qty = 1

        if reason == "illegible":
            if config.keep_illegible_traces:
                n_dots = min(qty, config.max_consecutive_traces)
                state["buf"].append(ILLEGIBLE_TRACE * n_dots)
        elif reason in {"lost", "lacuna"}:
            if unit == "line":
                # Entire missing line(s): ignore inline, or mark empty lacuna line
                return
            if config.keep_lacuna_marker:
                state["buf"].append(LACUNA_MARKER)
        return

    # Choice: prefer <orig> or <sic> (diplomatic scribal ink) over <reg>/<corr>
    if tag == "choice":
        preferred = None
        for child in elem:
            ctag = _local_name(child.tag)
            if ctag in {"orig", "sic", "abbr"}:
                preferred = child
                break
        if preferred is not None:
            _extract_tei_stream(preferred, lines_out=lines_out, state=state, config=config)
        return

    # Substitutions: take <add> (visible correction on papyrus) over <del>
    if tag == "subst":
        for child in elem:
            if _local_name(child.tag) == "add":
                _extract_tei_stream(child, lines_out=lines_out, state=state, config=config)
        return

    # Apparatus: INTF NTVMR uses <rdg type="orig" hand="firsthand">; EpiDoc uses <lem>.
    # Prefer firsthand/orig reading, then <lem>, then first <rdg> fallback.
    if tag == "app":
        preferred_app = None
        lem_elem = None
        first_rdg = None
        for child in elem:
            ctag = _local_name(child.tag)
            if ctag == "rdg":
                if first_rdg is None:
                    first_rdg = child
                rtype = (child.attrib.get("type") or "").lower()
                hand = (child.attrib.get("hand") or "").lower()
                if rtype == "orig" or hand == "firsthand":
                    preferred_app = child
                    break
            elif ctag == "lem" and lem_elem is None:
                lem_elem = child
        chosen = preferred_app if preferred_app is not None else (lem_elem if lem_elem is not None else first_rdg)
        if chosen is not None:
            _extract_tei_stream(chosen, lines_out=lines_out, state=state, config=config)
        return

    # Punctuation element in INTF / TEI
    if tag == "pc":
        txt = (elem.text or "").strip()
        if txt in {"·", "·", ".", ":", ";"} and config.keep_high_stop:
            state["buf"].append(HIGH_STOP)
        elif txt:
            state["buf"].append(txt)
        return

    # Track active combining marks for <unclear>, <hi rend="overline|supraline|diaeresis">, <abbr type="nomSac">
    prev_unclear = bool(state["in_unclear"])
    prev_overline = bool(state["in_overline"])
    prev_diaeresis = bool(state["in_diaeresis"])

    if tag == "unclear":
        state["in_unclear"] = True
    elif tag == "hi":
        rend = (elem.attrib.get("rend") or "").lower()
        if any(k in rend for k in ("overline", "supraline", "above")):
            state["in_overline"] = True
        if "diaeresis" in rend or "trema" in rend:
            state["in_diaeresis"] = True
    elif tag == "abbr" and (elem.attrib.get("type") or "").lower() == "nomsac":
        # Some INTF files wrap nomina sacra in <abbr type="nomSac"> without nested <hi rend="overline">
        has_nested_hi = any(_local_name(c.tag) == "hi" for c in elem)
        if not has_nested_hi:
            state["in_overline"] = True

    def _emit_text(chunk: str | None) -> None:
        if not chunk:
            return
        processed = chunk
        if state["in_unclear"] and config.keep_underdots:
            processed = _apply_mark_to_greek(processed, COMBINING_UNDERDOT)
        if state["in_overline"] and config.keep_overlines:
            processed = _apply_mark_to_greek(processed, COMBINING_OVERLINE)
        if state["in_diaeresis"] and config.keep_diaeresis:
            processed = _apply_mark_to_greek(processed, COMBINING_DIAERESIS)
        state["buf"].append(processed)

    _emit_text(elem.text)

    for child in elem:
        _extract_tei_stream(child, lines_out=lines_out, state=state, config=config)
        _emit_text(child.tail)

    state["in_unclear"] = prev_unclear
    state["in_overline"] = prev_overline
    state["in_diaeresis"] = prev_diaeresis


_RE_BAD_XML_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_RE_NAMED_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9._-]*);")
_RE_BARE_AMP = re.compile(r"&(?!#\d+;|#x[0-9a-fA-F]+;|(?:amp|lt|gt|quot|apos);)")
_STANDARD_XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


def _sanitize_xml_text(raw_text: str) -> str:
    """Best-effort pure-Python cleanup for mildly malformed INTF/TEI XML."""
    cleaned = _RE_BAD_XML_CHARS.sub("", raw_text)

    def _repl_entity(m: re.Match[str]) -> str:
        name = m.group(1)
        if name in _STANDARD_XML_ENTITIES:
            return m.group(0)
        resolved = unescape(f"&{name};")
        return resolved if resolved != f"&{name};" else ""

    cleaned = _RE_NAMED_ENTITY.sub(_repl_entity, cleaned)
    cleaned = _RE_BARE_AMP.sub("&amp;", cleaned)

    # Trim trailing junk after a top-level closing TEI/alto/PcGts tag if present
    for root_end in ("</TEI>", "</teiCorpus>", "</alto>", "</PcGts>"):
        idx = cleaned.rfind(root_end)
        if idx != -1:
            tail = cleaned[idx + len(root_end) :].strip()
            if tail:
                cleaned = cleaned[: idx + len(root_end)]
            break
    return cleaned


def _parse_xml_root(source: str | Path | bytes) -> tuple[ET.Element, str]:
    """Parse XML from path, bytes, or XML string with recovery fallback.

    Returns ``(root_element, inferred_stem)``.
    """
    inferred_stem = ""
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
        inferred_stem = source.stem
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        s = str(source)
        # Avoid OSError("File name too long") when raw XML string is passed
        looks_like_xml = s.lstrip().startswith("<")
        if not looks_like_xml:
            path = Path(s)
            if path.exists():
                raw_bytes = path.read_bytes()
                inferred_stem = path.stem
            else:
                raw_bytes = s.encode("utf-8")
        else:
            raw_bytes = s.encode("utf-8")

    try:
        return ET.fromstring(raw_bytes), inferred_stem
    except ET.ParseError:
        pass

    # Fallback 1: lxml tolerant parser (handles unclosed tags, broken attrs, trailing junk)
    try:
        from lxml import etree as lxml_etree  # type: ignore

        parser = lxml_etree.XMLParser(recover=True, encoding="utf-8")
        recovered = lxml_etree.fromstring(raw_bytes, parser=parser)
        if recovered is not None:
            re_bytes = lxml_etree.tostring(recovered, encoding="utf-8")
            return ET.fromstring(re_bytes), inferred_stem
    except Exception:
        pass

    # Fallback 2: pure-Python entity/control-char/trailing-junk sanitization
    text_decoded = raw_bytes.decode("utf-8", errors="replace")
    sanitized = _sanitize_xml_text(text_decoded)
    return ET.fromstring(sanitized.encode("utf-8")), inferred_stem


def detect_tei_format(source: str | Path | bytes) -> str:
    """Detect whether a TEI XML document uses EpiDoc (``<div type='edition'>``) or INTF format."""
    root, _ = _parse_xml_root(source)
    for elem in root.iter():
        if _local_name(elem.tag) == "div" and (elem.attrib.get("type") or "").lower() == "edition":
            return "epidoc"
    return "intf"


def parse_tei_diplomatic_xml(
    source: str | Path | bytes,
    *,
    config: NormalizationConfig | None = None,
    manuscript_id: str = "",
    source_format: str = "epidoc",
    drop_empty_lines: bool = True,
) -> list[TranscriptionLine]:
    """Parse EpiDoc (Papyri.info / DCLP) or INTF/NTVMR TEI XML into normalized diplomatic lines."""
    if config is None:
        config = NormalizationConfig()

    root, inferred_stem = _parse_xml_root(source)
    if not manuscript_id and inferred_stem:
        manuscript_id = inferred_stem

    # Locate the edition div if present (EpiDoc <div type="edition">), else <body>, else root
    target = root
    for elem in root.iter():
        if _local_name(elem.tag) == "div" and elem.attrib.get("type") == "edition":
            target = elem
            break
    else:
        for elem in root.iter():
            if _local_name(elem.tag) == "body":
                target = elem
                break

    raw_lines: list[dict[str, str]] = []
    state: dict[str, object] = {
        "page_id": "1",
        "column_id": "1",
        "line_number": "1",
        "started": False,
        "buf": [],
        "in_unclear": False,
        "in_overline": False,
        "in_diaeresis": False,
    }

    _extract_tei_stream(target, lines_out=raw_lines, state=state, config=config)

    # Flush trailing line
    if state["started"] or state["buf"]:
        raw_lines.append(
            {
                "page_id": str(state["page_id"]),
                "column_id": str(state["column_id"]),
                "line_number": str(state["line_number"]),
                "raw": "".join(state["buf"]),
            }
        )

    results: list[TranscriptionLine] = []
    for item in raw_lines:
        raw_text = item["raw"].strip()
        norm_text = normalize_leiden_diplomatic(raw_text, config=config, is_plain_leiden=False)
        if drop_empty_lines and not norm_text:
            continue
        results.append(
            TranscriptionLine(
                line_number=item["line_number"],
                raw_text=raw_text,
                normalized_text=norm_text,
                page_id=item["page_id"],
                column_id=item["column_id"],
                manuscript_id=manuscript_id,
                source_format=source_format,
            )
        )
    return results


def parse_epidoc_xml(
    source: str | Path | bytes,
    *,
    config: NormalizationConfig | None = None,
    manuscript_id: str = "",
    drop_empty_lines: bool = True,
) -> list[TranscriptionLine]:
    """Convenience wrapper for Papyri.info / DCLP EpiDoc TEI XML."""
    return parse_tei_diplomatic_xml(
        source,
        config=config,
        manuscript_id=manuscript_id,
        source_format="epidoc",
        drop_empty_lines=drop_empty_lines,
    )


def parse_intf_xml(
    source: str | Path | bytes,
    *,
    config: NormalizationConfig | None = None,
    manuscript_id: str = "",
    drop_empty_lines: bool = True,
) -> list[TranscriptionLine]:
    """Convenience wrapper for INTF / NTVMR / IGNTP TEI XML."""
    return parse_tei_diplomatic_xml(
        source,
        config=config,
        manuscript_id=manuscript_id,
        source_format="intf",
        drop_empty_lines=drop_empty_lines,
    )


def sanitize_folio_id(raw_folio: str) -> str:
    """Normalize a folio/page label into a filesystem-safe stem containing NO underscores."""
    text = (raw_folio or "").strip()
    if not text:
        return "p1"
    text = text.replace("_", "-").replace("/", "-").replace("\\", "-")
    text = re.sub(r"[\s.]+", "", text)
    text = re.sub(r"[^A-Za-z0-9-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    return text or "p1"


def split_tei_by_page(
    source: str | Path | bytes,
    *,
    config: NormalizationConfig | None = None,
    manuscript_id: str = "",
    source_format: str = "intf",
    drop_empty_lines: bool = True,
) -> dict[str, list[TranscriptionLine]]:
    """Parse a multi-folio TEI XML file and group ``TranscriptionLine`` objects by ``page_id``."""
    fmt = detect_tei_format(source) if source_format == "auto" else source_format
    lines = parse_tei_diplomatic_xml(
        source,
        config=config,
        manuscript_id=manuscript_id,
        source_format=fmt,
        drop_empty_lines=drop_empty_lines,
    )
    pages: dict[str, list[TranscriptionLine]] = {}
    for ln in lines:
        pages.setdefault(ln.page_id or "1", []).append(ln)
    return pages


def split_tei_xml_to_folio_files(
    source: str | Path | bytes,
    output_dir: str | Path,
    *,
    manuscript_id: str,
    config: NormalizationConfig | None = None,
    source_format: str = "intf",
    min_lines: int = 1,
) -> dict[str, Path]:
    """Split a multi-folio TEI XML into per-folio TEI XML files ``<manuscript_id>_<folio>.xml``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt = detect_tei_format(source) if source_format == "auto" else source_format
    pages = split_tei_by_page(
        source,
        config=config,
        manuscript_id=manuscript_id,
        source_format=fmt,
        drop_empty_lines=True,
    )

    tei_ns = TEI_NS
    written: dict[str, Path] = {}
    used_stems: set[str] = set()

    for page_id, page_lines in pages.items():
        if len(page_lines) < min_lines:
            continue

        base_stem = sanitize_folio_id(page_id)
        folio_stem = base_stem
        suffix = 2
        while folio_stem in used_stems:
            folio_stem = f"{base_stem}-{suffix}"
            suffix += 1
        used_stems.add(folio_stem)

        ET.register_namespace("", tei_ns)
        tei = ET.Element(f"{{{tei_ns}}}TEI")
        tei.text = "\n  "
        text_el = ET.SubElement(tei, f"{{{tei_ns}}}text")
        text_el.text = "\n    "
        text_el.tail = "\n"
        body = ET.SubElement(text_el, f"{{{tei_ns}}}body")
        body.tail = "\n  "

        if fmt == "epidoc":
            body.text = "\n      "
            container = ET.SubElement(body, f"{{{tei_ns}}}div", {"type": "edition"})
            container.text = "\n        "
            container.tail = "\n    "
            indent_ws = "\n        "
        else:
            body.text = "\n      "
            container = body
            indent_ws = "\n      "

        pb = ET.SubElement(container, f"{{{tei_ns}}}pb", {"n": str(page_id)})
        pb.tail = indent_ws

        last_col: str | None = None
        for idx, ln in enumerate(page_lines):
            if ln.column_id != last_col:
                cb = ET.SubElement(container, f"{{{tei_ns}}}cb", {"n": str(ln.column_id)})
                cb.tail = indent_ws
                last_col = ln.column_id
            lb = ET.SubElement(container, f"{{{tei_ns}}}lb", {"n": str(ln.line_number)})
            tail_ws = "\n      " if fmt == "epidoc" else "\n    "
            lb.tail = ln.raw_text + (tail_ws if idx == len(page_lines) - 1 else indent_ws)

        out_path = out_dir / f"{manuscript_id}_{folio_stem}.xml"
        ET.ElementTree(tei).write(out_path, encoding="utf-8", xml_declaration=True)
        written[page_id] = out_path

    return written


def _format_points(pts: Sequence[tuple[int, int]]) -> str:
    return " ".join(f"{int(x)},{int(y)}" for x, y in pts)


def _parse_points(points_str: str) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    for token in points_str.strip().split():
        if "," not in token:
            continue
        xs, ys = token.split(",", 1)
        pts.append((int(round(float(xs))), int(round(float(ys)))))
    return pts


def _parse_alto_points(points_str: str) -> list[tuple[int, int]]:
    """Parse ALTO polygon/baseline coordinate strings (both ``x y x y`` and ``x,y x,y``)."""
    cleaned = points_str.strip()
    if not cleaned:
        return []
    if "," in cleaned:
        return _parse_points(cleaned)
    nums = cleaned.split()
    pts: list[tuple[int, int]] = []
    for i in range(0, len(nums) - 1, 2):
        pts.append((int(round(float(nums[i]))), int(round(float(nums[i + 1])))))
    return pts


def _bbox_from_points(pts: Sequence[tuple[int, int]]) -> tuple[int, int, int, int]:
    if not pts:
        return (0, 0, 0, 0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def write_pagexml(doc: PageDocument, output_path: str | Path) -> Path:
    """Export a ``PageDocument`` to Kraken & eScriptorium compatible PAGE XML (2019-07-15)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ET.register_namespace("", PAGEXML_NS)
    pc_gts = ET.Element(f"{{{PAGEXML_NS}}}PcGts")
    meta = ET.SubElement(pc_gts, f"{{{PAGEXML_NS}}}Metadata")
    creator = ET.SubElement(meta, f"{{{PAGEXML_NS}}}Creator")
    creator.text = "papyri-kraken-htr"

    page = ET.SubElement(
        pc_gts,
        f"{{{PAGEXML_NS}}}Page",
        {
            "imageFilename": doc.image_filename,
            "imageWidth": str(doc.image_width),
            "imageHeight": str(doc.image_height),
        },
    )

    # Group lines by region_id preserving insertion order
    regions: dict[str, list[PageLine]] = {}
    for line in doc.lines:
        regions.setdefault(line.region_id or "r1", []).append(line)

    for reg_id, reg_lines in regions.items():
        all_pts = [p for ln in reg_lines for p in (ln.boundary or ln.baseline)]
        rx, ry, rw, rh = _bbox_from_points(all_pts)
        reg_poly = [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)]
        text_region = ET.SubElement(
            page,
            f"{{{PAGEXML_NS}}}TextRegion",
            {"id": reg_id, "custom": "structure {type:MainZone;}"},
        )
        ET.SubElement(text_region, f"{{{PAGEXML_NS}}}Coords", {"points": _format_points(reg_poly)})

        for ln in reg_lines:
            tl = ET.SubElement(text_region, f"{{{PAGEXML_NS}}}TextLine", {"id": ln.line_id})
            if ln.boundary:
                ET.SubElement(tl, f"{{{PAGEXML_NS}}}Coords", {"points": _format_points(ln.boundary)})
            if ln.baseline:
                ET.SubElement(tl, f"{{{PAGEXML_NS}}}Baseline", {"points": _format_points(ln.baseline)})
            te_attrs = {}
            if ln.confidence is not None:
                te_attrs["conf"] = f"{ln.confidence:.4f}"
            te = ET.SubElement(tl, f"{{{PAGEXML_NS}}}TextEquiv", te_attrs)
            uni = ET.SubElement(te, f"{{{PAGEXML_NS}}}Unicode")
            uni.text = ln.text

    tree = ET.ElementTree(pc_gts)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def read_pagexml(xml_path: str | Path) -> PageDocument:
    """Read a PAGE XML file into a ``PageDocument``."""
    path = Path(xml_path)
    root, _ = _parse_xml_root(path)

    page_elem = None
    for elem in root.iter():
        if _local_name(elem.tag) == "Page":
            page_elem = elem
            break
    if page_elem is None:
        raise ValueError(f"No <Page> element found in PAGE XML: {path}")

    doc = PageDocument(
        image_filename=page_elem.attrib.get("imageFilename", ""),
        image_width=int(round(float(page_elem.attrib.get("imageWidth", 0) or 0))),
        image_height=int(round(float(page_elem.attrib.get("imageHeight", 0) or 0))),
        folio_id=path.stem,
    )

    for reg in page_elem:
        if _local_name(reg.tag) != "TextRegion":
            continue
        reg_id = reg.attrib.get("id", "r1")
        for child in reg:
            if _local_name(child.tag) != "TextLine":
                continue
            line_id = child.attrib.get("id", f"l{len(doc.lines) + 1}")
            boundary: list[tuple[int, int]] = []
            baseline: list[tuple[int, int]] = []
            text = ""
            conf: float | None = None
            for sub in child:
                sname = _local_name(sub.tag)
                if sname == "Coords":
                    boundary = _parse_points(sub.attrib.get("points", ""))
                elif sname == "Baseline":
                    baseline = _parse_points(sub.attrib.get("points", ""))
                elif sname == "TextEquiv":
                    if "conf" in sub.attrib:
                        try:
                            conf = float(sub.attrib["conf"])
                        except ValueError:
                            conf = None
                    for uni in sub:
                        if _local_name(uni.tag) == "Unicode":
                            text = uni.text or ""
            doc.lines.append(
                PageLine(
                    line_id=line_id,
                    baseline=baseline,
                    boundary=boundary,
                    text=text,
                    confidence=conf,
                    region_id=reg_id,
                )
            )
    return doc


def write_altoxml(doc: PageDocument, output_path: str | Path) -> Path:
    """Export a ``PageDocument`` to ALTO v4 XML (compatible with Kraken & eScriptorium)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ET.register_namespace("", ALTO_NS)
    alto = ET.Element(f"{{{ALTO_NS}}}alto")
    desc = ET.SubElement(alto, f"{{{ALTO_NS}}}Description")
    unit = ET.SubElement(desc, f"{{{ALTO_NS}}}MeasurementUnit")
    unit.text = "pixel"
    src_img = ET.SubElement(desc, f"{{{ALTO_NS}}}sourceImageInformation")
    fn = ET.SubElement(src_img, f"{{{ALTO_NS}}}fileName")
    fn.text = doc.image_filename

    layout = ET.SubElement(alto, f"{{{ALTO_NS}}}Layout")
    page = ET.SubElement(
        layout,
        f"{{{ALTO_NS}}}Page",
        {
            "ID": doc.folio_id or "page_1",
            "WIDTH": str(doc.image_width),
            "HEIGHT": str(doc.image_height),
            "PHYSICAL_IMG_NR": "1",
        },
    )
    print_space = ET.SubElement(
        page,
        f"{{{ALTO_NS}}}PrintSpace",
        {
            "HPOS": "0",
            "VPOS": "0",
            "WIDTH": str(doc.image_width),
            "HEIGHT": str(doc.image_height),
        },
    )

    regions: dict[str, list[PageLine]] = {}
    for ln in doc.lines:
        regions.setdefault(ln.region_id or "r1", []).append(ln)

    for reg_id, reg_lines in regions.items():
        all_pts = [p for ln in reg_lines for p in (ln.boundary or ln.baseline)]
        rx, ry, rw, rh = _bbox_from_points(all_pts)
        tb = ET.SubElement(
            print_space,
            f"{{{ALTO_NS}}}TextBlock",
            {
                "ID": reg_id,
                "HPOS": str(rx),
                "VPOS": str(ry),
                "WIDTH": str(rw),
                "HEIGHT": str(rh),
            },
        )
        for ln in reg_lines:
            lx, ly, lw, lh = _bbox_from_points(ln.boundary or ln.baseline)
            tl_attrs = {
                "ID": ln.line_id,
                "HPOS": str(lx),
                "VPOS": str(ly),
                "WIDTH": str(lw),
                "HEIGHT": str(lh),
            }
            if ln.baseline:
                tl_attrs["BASELINE"] = " ".join(f"{int(x)} {int(y)}" for x, y in ln.baseline)
            tl = ET.SubElement(tb, f"{{{ALTO_NS}}}TextLine", tl_attrs)
            if ln.boundary:
                shape = ET.SubElement(tl, f"{{{ALTO_NS}}}Shape")
                ET.SubElement(
                    shape,
                    f"{{{ALTO_NS}}}Polygon",
                    {"POINTS": " ".join(f"{int(x)} {int(y)}" for x, y in ln.boundary)},
                )
            str_attrs = {
                "ID": f"{ln.line_id}_s1",
                "CONTENT": ln.text,
                "HPOS": str(lx),
                "VPOS": str(ly),
                "WIDTH": str(lw),
                "HEIGHT": str(lh),
            }
            if ln.confidence is not None:
                str_attrs["WC"] = f"{ln.confidence:.4f}"
            ET.SubElement(tl, f"{{{ALTO_NS}}}String", str_attrs)

    tree = ET.ElementTree(alto)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def read_altoxml(xml_path: str | Path) -> PageDocument:
    """Read an ALTO v3/v4 XML file into a ``PageDocument``."""
    path = Path(xml_path)
    root, _ = _parse_xml_root(path)

    image_filename = ""
    for elem in root.iter():
        if _local_name(elem.tag) == "fileName" and (elem.text or "").strip():
            image_filename = elem.text.strip()
            break

    page_elem = None
    for elem in root.iter():
        if _local_name(elem.tag) == "Page":
            page_elem = elem
            break
    if page_elem is None:
        raise ValueError(f"No <Page> element found in ALTO XML: {path}")

    doc = PageDocument(
        image_filename=image_filename or page_elem.attrib.get("ID", ""),
        image_width=int(round(float(page_elem.attrib.get("WIDTH", 0) or 0))),
        image_height=int(round(float(page_elem.attrib.get("HEIGHT", 0) or 0))),
        folio_id=path.stem,
    )

    def _collect_text_lines(container: ET.Element, default_region_id: str) -> None:
        for child in container:
            cname = _local_name(child.tag)
            if cname == "TextBlock":
                reg_id = child.attrib.get("ID", default_region_id)
                _collect_text_lines(child, reg_id)
            elif cname in {"PrintSpace", "ComposedBlock", "Illustration"}:
                _collect_text_lines(child, default_region_id)
            elif cname == "TextLine":
                line_id = child.attrib.get("ID", f"l{len(doc.lines) + 1}")
                baseline = _parse_alto_points(child.attrib.get("BASELINE", ""))
                boundary: list[tuple[int, int]] = []
                text_parts: list[str] = []
                wcs: list[float] = []

                for sub in child:
                    sname = _local_name(sub.tag)
                    if sname == "Shape":
                        for poly in sub:
                            if _local_name(poly.tag) == "Polygon":
                                boundary = _parse_alto_points(poly.attrib.get("POINTS", ""))
                                break
                    elif sname == "String":
                        content = sub.attrib.get("CONTENT", "")
                        if content:
                            text_parts.append(content)
                        if "WC" in sub.attrib:
                            try:
                                wcs.append(float(sub.attrib["WC"]))
                            except ValueError:
                                pass
                    elif sname == "SP":
                        text_parts.append(" ")

                if not boundary:
                    try:
                        lx = int(round(float(child.attrib.get("HPOS", 0))))
                        ly = int(round(float(child.attrib.get("VPOS", 0))))
                        lw = int(round(float(child.attrib.get("WIDTH", 0))))
                        lh = int(round(float(child.attrib.get("HEIGHT", 0))))
                        if lw > 0 and lh > 0:
                            boundary = [(lx, ly), (lx + lw, ly), (lx + lw, ly + lh), (lx, ly + lh)]
                    except ValueError:
                        boundary = []

                conf = (sum(wcs) / len(wcs)) if wcs else None
                doc.lines.append(
                    PageLine(
                        line_id=line_id,
                        baseline=baseline,
                        boundary=boundary,
                        text="".join(text_parts),
                        confidence=conf,
                        region_id=default_region_id,
                    )
                )

    _collect_text_lines(page_elem, "r1")
    return doc


def normalize_pagexml_file(
    input_xml: str | Path,
    output_xml: str | Path,
    *,
    config: NormalizationConfig | None = None,
    is_plain_leiden: bool = True,
) -> tuple[PageDocument, int]:
    """Normalize all line texts in an existing PAGE XML file (useful for Stage A datasets)."""
    doc = read_pagexml(input_xml)
    kept: list[PageLine] = []
    dropped = 0
    for ln in doc.lines:
        norm = normalize_leiden_diplomatic(ln.text, config=config, is_plain_leiden=is_plain_leiden)
        if not norm:
            dropped += 1
            continue
        ln.text = norm
        kept.append(ln)
    doc.lines = kept
    write_pagexml(doc, output_xml)
    return doc, dropped


def normalize_htr_xml_file(
    input_xml: str | Path,
    output_xml: str | Path,
    *,
    config: NormalizationConfig | None = None,
    is_plain_leiden: bool = True,
) -> tuple[PageDocument, int]:
    """Auto-detect PAGE XML vs ALTO XML, normalize all lines, and export PAGE XML."""
    in_path = Path(input_xml)
    root, _ = _parse_xml_root(in_path)
    root_name = _local_name(root.tag).lower()
    doc = read_altoxml(in_path) if root_name == "alto" else read_pagexml(in_path)

    kept: list[PageLine] = []
    dropped = 0
    for ln in doc.lines:
        norm = normalize_leiden_diplomatic(ln.text, config=config, is_plain_leiden=is_plain_leiden)
        if not norm:
            dropped += 1
            continue
        ln.text = norm
        kept.append(ln)
    doc.lines = kept
    write_pagexml(doc, output_xml)
    return doc, dropped

