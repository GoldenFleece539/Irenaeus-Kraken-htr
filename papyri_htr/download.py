"""Dataset & pretrained model downloader and auditor for papyri-kraken-htr.

Supports:
- Stage A (Greek biblical majuscule parchment codices from IGNTP/ITSEE GitHub TEI,
  INTF NTVMR API, and open IIIF 2.x/3.x manifests: CUDL, Gallica, DigiVatLib)
- Stage B (2nd-4th c. CE Greek Christian papyri from INTF NTVMR, DigiVatLib IIIF,
  and DCLP / papyri.info EpiDoc TEI paired with Oxford SDS Figshare images)
- Non-binarized PP-OCRv6 base model downloads from Zenodo (with MD5 verification)
  and HuggingFace Hub fallback
- Pure-Python ``urllib.request`` fallback when ``requests`` is not installed
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = max(getattr(Image, "MAX_IMAGE_PIXELS", 250_000_000) or 250_000_000, 250_000_000)

from .normalization import NormalizationConfig, normalize_leiden_diplomatic, validate_alphabet
from .xml_parsers import (
    TEI_NS,
    _parse_xml_root,
    detect_tei_format,
    parse_tei_diplomatic_xml,
    read_altoxml,
    read_pagexml,
    sanitize_folio_id,
    split_tei_by_page,
)


T = TypeVar("T")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".jp2")
DEFAULT_USER_AGENT = "papyri-kraken-htr/0.1 (non-commercial academic HTR research)"
NTVMR_BASE = "https://ntvmr.uni-muenster.de/community/vmr/api"

# Christian papyrological / literary keywords for optional local DCLP/IDP discovery
CHRISTIAN_KEYWORDS = (
    "christian",
    "new testament",
    "old testament",
    "septuagint",
    "gospel",
    "matthew",
    "mark",
    "luke",
    "john",
    "acts",
    "pauline",
    "epistle",
    "revelation",
    "apocalypse",
    "psalm",
    "hermas",
    "didache",
    "barnabas",
    "clement",
    "ignatius",
    "irenaeus",
    "origen",
    "melito",
    "apocryph",
    "liturg",
    "prayer",
    "hymn",
    "homil",
    "patristic",
    "nomen sacrum",
    "nomina sacra",
    "amulet",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class IIIFCanvas:
    """Normalized canvas entry parsed from a IIIF Presentation v2 or v3 manifest."""

    index: int
    label: str
    image_url: str
    width: int | None = None
    height: int | None = None
    fallback_urls: tuple[str, ...] = ()


@dataclass
class NTVMRPage:
    """Metadata for a single manuscript page from the INTF NTVMR API."""

    doc_id: int
    page_id: str
    folio: str
    image_url: str | None = None
    fallback_urls: tuple[str, ...] = ()
    tei_url: str | None = None
    has_transcription: bool = True
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class ManuscriptDownloadReport:
    """Download outcome summary for a single manuscript or model artifact."""

    manuscript_id: str
    stage: str
    source: str
    images_downloaded: int = 0
    images_skipped: int = 0
    tei_files_written: int = 0
    paired_folios: int = 0
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class DatasetAuditReport:
    """Integrity and normalization audit across local Stage A, Stage B, and pretrained dirs."""

    root_dir: str
    stage_a_raw_pairs: int = 0
    stage_a_tei_images: int = 0
    stage_a_tei_xmls: int = 0
    stage_a_tei_paired: int = 0
    stage_b_images: int = 0
    stage_b_xmls: int = 0
    stage_b_paired: int = 0
    stage_b_unpaired_images: int = 0
    stage_b_unpaired_xmls: int = 0
    pretrained_models: list[str] = field(default_factory=list)
    manuscript_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    alphabet_warnings: list[str] = field(default_factory=list)
    ready_for_stage_a: bool = False
    ready_for_stage_b: bool = False

    def to_markdown(self) -> str:
        """Render the audit report as readable Markdown for notebooks/logs."""
        lines = [
            f"### Dataset Audit ({self.root_dir})",
            "",
            "| Asset / Stage | Count / Status |",
            "|---|---|",
            f"| Pretrained models | {len(self.pretrained_models)} ({', '.join(self.pretrained_models) or 'none'}) |",
            f"| Stage A raw paired (PAGE/ALTO + image) | {self.stage_a_raw_pairs} |",
            f"| Stage A TEI paired folios | {self.stage_a_tei_paired} (images={self.stage_a_tei_images}, xml={self.stage_a_tei_xmls}) |",
            f"| Stage B paired folios | {self.stage_b_paired} (images={self.stage_b_images}, xml={self.stage_b_xmls}) |",
            f"| Stage B unpaired images / XMLs | {self.stage_b_unpaired_images} / {self.stage_b_unpaired_xmls} |",
            f"| Ready for Stage A | `{self.ready_for_stage_a}` |",
            f"| Ready for Stage B | `{self.ready_for_stage_b}` |",
            "",
        ]
        if self.manuscript_counts:
            lines.extend(
                [
                    "#### Per-Manuscript Counts",
                    "| Manuscript | Stage A Raw | Stage A TEI Paired | Stage B Paired | Stage B Images | Stage B XML |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for ms_id in sorted(self.manuscript_counts.keys()):
                c = self.manuscript_counts[ms_id]
                lines.append(
                    f"| `{ms_id}` | {c.get('stage_a_raw', 0)} | {c.get('stage_a_tei_paired', 0)} | "
                    f"{c.get('stage_b_paired', 0)} | {c.get('stage_b_images', 0)} | {c.get('stage_b_xmls', 0)} |"
                )
            lines.append("")

        if self.alphabet_warnings:
            lines.append("#### Alphabet Warnings")
            for warn in self.alphabet_warnings[:25]:
                lines.append(f"- {warn}")
        else:
            lines.append("#### Alphabet Check\nNo unexpected codepoints sampled across Stage A/B transcriptions.")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Catalog & HTTP transport helpers (with stdlib urllib fallback)
# ---------------------------------------------------------------------------


def load_dataset_catalog(catalog_path: str | Path | None = None) -> dict[str, Any]:
    """Load the curated Stage A / Stage B dataset catalog JSON."""
    if catalog_path is None:
        path = Path(__file__).resolve().parent.parent / "configs" / "dataset_catalog.json"
    else:
        path = Path(catalog_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for req_key in ("defaults", "pretrained_models", "stage_a_majuscules", "stage_b_papyri"):
        if req_key not in data:
            raise ValueError(f"Catalog {path} missing required key '{req_key}'")
    return data


class _StdlibResponse:
    """Minimal ``requests.Response``-compatible wrapper backed by ``urllib.request``."""

    def __init__(self, status_code: int, content: bytes, headers: dict[str, str], url: str):
        self.status_code = status_code
        self.content = content
        self.headers = headers
        self.url = url

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i : i + chunk_size]

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise HTTPError(self.url, self.status_code, f"HTTP {self.status_code}", self.headers, None)


class _StdlibSession:
    """Pure-Python HTTP GET session used when ``requests`` is unavailable."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT):
        self.headers = {"User-Agent": user_agent}

    def get(
        self,
        url: str,
        *,
        timeout: float = 60.0,
        headers: dict[str, str] | None = None,
        stream: bool = False,
        **_: Any,
    ) -> _StdlibResponse:
        merged_headers = dict(self.headers)
        if headers:
            merged_headers.update(headers)
        req = Request(url, headers=merged_headers)
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                return _StdlibResponse(
                    status_code=getattr(resp, "status", 200),
                    content=data,
                    headers=dict(resp.headers.items()) if resp.headers else {},
                    url=url,
                )
        except HTTPError as exc:
            body = exc.read() if hasattr(exc, "read") else b""
            return _StdlibResponse(
                status_code=exc.code,
                content=body,
                headers=dict(exc.headers.items()) if exc.headers else {},
                url=url,
            )


def _create_http_session(user_agent: str = DEFAULT_USER_AGENT):
    """Create a retry-enabled HTTP session (``requests.Session`` or stdlib fallback)."""
    try:
        import requests  # type: ignore
        from requests.adapters import HTTPAdapter  # type: ignore
        from urllib3.util.retry import Retry  # type: ignore

        sess = requests.Session()
        sess.headers.update({"User-Agent": user_agent})
        retry = Retry(
            total=3,
            backoff_factor=0.8,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
        )
        adapter = HTTPAdapter(max_retries=retry)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        return sess
    except ImportError:
        return _StdlibSession(user_agent=user_agent)


def _http_get(session, url: str, *, timeout: float = 60.0, stream: bool = False):
    try:
        resp = session.get(url, timeout=timeout, stream=stream)
    except TypeError:
        resp = session.get(url, timeout=timeout)
    return resp


def _resp_bytes(resp) -> bytes:
    if hasattr(resp, "content") and resp.content is not None:
        return bytes(resp.content)
    if hasattr(resp, "iter_content"):
        return b"".join(resp.iter_content(chunk_size=65536))
    if hasattr(resp, "text") and resp.text is not None:
        return str(resp.text).encode("utf-8")
    return b""


def _resp_text(resp) -> str:
    if hasattr(resp, "text") and isinstance(resp.text, str):
        return resp.text
    return _resp_bytes(resp).decode("utf-8", errors="replace")


def _resp_json(resp) -> Any:
    if hasattr(resp, "json") and callable(resp.json):
        return resp.json()
    return json.loads(_resp_text(resp))


def _check_status(resp, url: str) -> None:
    status = getattr(resp, "status_code", 200)
    if status >= 400:
        raise RuntimeError(f"HTTP {status} fetching {url}")


def _is_csntm_url(url: str | None) -> bool:
    return bool(url and "csntm.org" in url.lower())


def select_evenly_spaced(items: Sequence[T], max_count: int | None) -> list[T]:
    """Deterministically sample up to ``max_count`` evenly spaced items preserving order."""
    total = len(items)
    if max_count is None or max_count <= 0 or total <= max_count:
        return list(items)
    if max_count == 1:
        return [items[0]]

    indices: list[int] = []
    seen: set[int] = set()
    for i in range(max_count):
        idx = round(i * (total - 1) / (max_count - 1))
        if idx not in seen:
            indices.append(idx)
            seen.add(idx)

    # Guard against rounding collisions (unlikely when total >= max_count)
    if len(indices) < max_count:
        for idx in range(total):
            if idx not in seen:
                indices.append(idx)
                seen.add(idx)
                if len(indices) == max_count:
                    break
        indices.sort()

    return [items[i] for i in indices]


# ---------------------------------------------------------------------------
# Image downloading & downscaling (HTR-optimal RGB JPEG <= 2400 px)
# ---------------------------------------------------------------------------


def download_and_resize_image(
    url: str,
    out_path: str | Path,
    *,
    max_width: int = 2400,
    jpeg_quality: int = 92,
    session=None,
    fallback_urls: Sequence[str] = (),
    crop_half: str | None = None,
    overwrite: bool = False,
    timeout: float = 60.0,
) -> tuple[Path, bool]:
    """Download an image atomically, convert to RGB, and cap width at ``max_width`` px.

    Returns ``(output_path, downloaded_bool)`` where ``False`` indicates an existing
    non-empty file was reused cleanly for resumable runs.
    """
    dest = Path(out_path)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest, False

    dest.parent.mkdir(parents=True, exist_ok=True)
    sess = session or _create_http_session()

    candidates: list[str] = []
    for candidate in (url, *fallback_urls):
        if candidate and candidate not in candidates and not _is_csntm_url(candidate):
            candidates.append(candidate)

    if not candidates:
        raise ValueError(f"No valid non-CSNTM download URL provided for {dest}")

    errors: list[str] = []
    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for cand in candidates:
        try:
            resp = _http_get(sess, cand, timeout=timeout, stream=False)
            _check_status(resp, cand)
            raw_bytes = _resp_bytes(resp)
            if not raw_bytes:
                raise ValueError("Empty response body")

            with Image.open(io.BytesIO(raw_bytes)) as opened:
                im = ImageOps.exif_transpose(opened)
                if im.mode in ("RGBA", "LA", "PA"):
                    bg = Image.new("RGB", im.size, (255, 255, 255))
                    alpha = im.split()[-1]
                    bg.paste(im.convert("RGB"), mask=alpha)
                    im = bg
                elif im.mode != "RGB":
                    im = im.convert("RGB")

                if crop_half == "left":
                    im = im.crop((0, 0, max(1, im.width // 2), im.height))
                elif crop_half == "right":
                    im = im.crop((im.width // 2, 0, im.width, im.height))

                if max_width > 0 and im.width > max_width:
                    new_h = max(1, round(im.height * (max_width / im.width)))
                    im = im.resize((max_width, new_h), resample=resampling)

                tmp_path = dest.with_name(dest.name + ".tmp")
                try:
                    im.save(tmp_path, format="JPEG", quality=jpeg_quality, optimize=True)
                    tmp_path.replace(dest)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

            return dest, True
        except Exception as exc:
            errors.append(f"{cand}: {exc}")

    raise RuntimeError(f"Failed downloading image to {dest}: {'; '.join(errors)}")


# ---------------------------------------------------------------------------
# IIIF Presentation v2 / v3 manifest parsing & folio matching
# ---------------------------------------------------------------------------


def _extract_iiif_label(label_obj: Any, default: str = "") -> str:
    if isinstance(label_obj, str):
        return label_obj.strip()
    if isinstance(label_obj, list):
        parts = [_extract_iiif_label(item) for item in label_obj]
        joined = " ".join(p for p in parts if p)
        return joined or default
    if isinstance(label_obj, dict):
        if "@value" in label_obj:
            return str(label_obj["@value"]).strip()
        for lang in ("none", "en", "el", "grc", "fr", "it", "de"):
            val = label_obj.get(lang)
            if isinstance(val, list) and val:
                return str(val[0]).strip()
            if isinstance(val, str) and val.strip():
                return val.strip()
        for val in label_obj.values():
            extracted = _extract_iiif_label(val)
            if extracted:
                return extracted
    return default


def _extract_service_id(service_obj: Any) -> str | None:
    if isinstance(service_obj, list) and service_obj:
        service_obj = service_obj[0]
    if isinstance(service_obj, dict):
        sid = service_obj.get("@id") or service_obj.get("id")
        if isinstance(sid, str) and sid.startswith(("http://", "https://")):
            return sid.rstrip("/")
    return None


def _build_canvas_urls(
    resource_id: str | None,
    service_id: str | None,
    width: int | None,
    *,
    preferred_width: int = 2400,
) -> tuple[str, tuple[str, ...]]:
    urls: list[str] = []
    if service_id:
        if width is None or width > preferred_width:
            urls.append(f"{service_id}/full/{preferred_width},/0/default.jpg")
        else:
            urls.append(f"{service_id}/full/max/0/default.jpg")
            urls.append(f"{service_id}/full/full/0/default.jpg")
    if resource_id and resource_id.startswith(("http://", "https://")):
        urls.append(resource_id)
    if service_id:
        urls.append(f"{service_id}/full/max/0/default.jpg")
        urls.append(f"{service_id}/full/full/0/default.jpg")

    deduped: list[str] = []
    for u in urls:
        if u and u not in deduped:
            deduped.append(u)

    if not deduped:
        return "", ()
    return deduped[0], tuple(deduped[1:])


def parse_iiif_manifest(manifest_json: dict[str, Any]) -> list[IIIFCanvas]:
    """Parse IIIF Presentation v2 (``sequences``) or v3 (``items``) into ``IIIFCanvas`` entries."""
    canvases: list[IIIFCanvas] = []

    # IIIF v2
    sequences = manifest_json.get("sequences")
    if isinstance(sequences, list) and sequences:
        raw_canvases = sequences[0].get("canvases", []) or []
        for idx, cv in enumerate(raw_canvases):
            if not isinstance(cv, dict):
                continue
            label = _extract_iiif_label(cv.get("label"), default=f"f{idx + 1}")
            width = cv.get("width")
            height = cv.get("height")
            images = cv.get("images") or []
            res = images[0].get("resource", {}) if images and isinstance(images[0], dict) else {}
            if isinstance(res, list) and res:
                res = res[0]
            if not isinstance(res, dict):
                continue
            res_id = res.get("@id") or res.get("id")
            svc_id = _extract_service_id(res.get("service"))
            w_val = res.get("width") or width
            h_val = res.get("height") or height
            primary, fallbacks = _build_canvas_urls(
                res_id,
                svc_id,
                int(w_val) if isinstance(w_val, (int, float)) else None,
            )
            if primary:
                canvases.append(
                    IIIFCanvas(
                        index=idx,
                        label=label,
                        image_url=primary,
                        width=int(w_val) if isinstance(w_val, (int, float)) else None,
                        height=int(h_val) if isinstance(h_val, (int, float)) else None,
                        fallback_urls=fallbacks,
                    )
                )
        return canvases

    # IIIF v3
    items = manifest_json.get("items")
    if isinstance(items, list):
        for idx, cv in enumerate(items):
            if not isinstance(cv, dict):
                continue
            label = _extract_iiif_label(cv.get("label"), default=f"f{idx + 1}")
            width = cv.get("width")
            height = cv.get("height")
            anno_pages = cv.get("items") or []
            if not anno_pages or not isinstance(anno_pages[0], dict):
                continue
            annos = anno_pages[0].get("items") or []
            if not annos or not isinstance(annos[0], dict):
                continue
            body = annos[0].get("body") or {}
            if isinstance(body, list) and body:
                body = body[0]
            if not isinstance(body, dict):
                continue
            res_id = body.get("id") or body.get("@id")
            svc_id = _extract_service_id(body.get("service"))
            w_val = body.get("width") or width
            h_val = body.get("height") or height
            primary, fallbacks = _build_canvas_urls(
                res_id,
                svc_id,
                int(w_val) if isinstance(w_val, (int, float)) else None,
            )
            if primary:
                canvases.append(
                    IIIFCanvas(
                        index=idx,
                        label=label,
                        image_url=primary,
                        width=int(w_val) if isinstance(w_val, (int, float)) else None,
                        height=int(h_val) if isinstance(h_val, (int, float)) else None,
                        fallback_urls=fallbacks,
                    )
                )

    return canvases


_RE_FOLIO_EXTRACT = re.compile(
    r"(?:^|[\s,;(])(?:fol(?:io)?\.?|ff?\.?|pp?\.?|page)?\s*0*(\d+)\s*(recto|verso|[rv])?(?=$|[\s,;):])",
    re.IGNORECASE,
)


def normalize_folio_key(raw: str) -> str:
    """Normalize folio/page labels like ``'fol. 001v (Mt 1)'``, ``'1A.7r'``, or ``'f12 verso'`` -> ``'1v'``, ``'7r'``, ``'12v'``."""
    text = (raw or "").strip().lower()
    if not text:
        return ""
    # Strip DigiVatLib glass-plate / frame prefixes such as "1A.7r" or "12B.3v"
    text = re.sub(r"^\s*\d+[a-z]\.\s*", "", text)
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\brecto\b", "r", text)
    text = re.sub(r"\bverso\b", "v", text)

    m = _RE_FOLIO_EXTRACT.search(text)
    if m:
        num = m.group(1)
        side = (m.group(2) or "").lower()
        if side.startswith("r"):
            side = "r"
        elif side.startswith("v"):
            side = "v"
        return f"{int(num)}{side}"

    compact = re.sub(r"[^a-z0-9]", "", text)
    compact = re.sub(r"^(?:folio|fol|page|f|p)+", "", compact)
    m2 = re.match(r"^0*(\d+)([rv]?)$", compact)
    if m2:
        return f"{int(m2.group(1))}{m2.group(2)}"
    return compact


def match_folio_to_canvas(
    folio: str,
    canvases: Sequence[IIIFCanvas],
    *,
    strict: bool = False,
) -> IIIFCanvas | None:
    """Match a folio identifier (e.g. ``'1v'``, ``'f. 012r'``) against IIIF canvases."""
    target = normalize_folio_key(folio)
    if not target:
        return None

    # 1. Exact normalized label match
    for cv in canvases:
        if normalize_folio_key(cv.label) == target:
            return cv

    if strict:
        return None

    # 2. Check normalized numeric prefix/token boundary inside canvas labels (e.g. "f. 12v (Acts 1:1)")
    token_pat = re.compile(
        r"(?:^|[^0-9])0*" + re.escape(target) + r"(?:$|[^a-z0-9])",
        re.IGNORECASE,
    )
    for cv in canvases:
        cleaned = re.sub(r"^\s*\d+[a-z]\.\s*", "", cv.label.lower())
        cleaned = re.sub(r"\brecto\b", "r", re.sub(r"\bverso\b", "v", cleaned))
        if token_pat.search(cleaned):
            return cv

    # 3. Fallback without r/v suffix only if target itself had no side
    if not target.endswith(("r", "v")):
        num_pat = re.compile(rf"(?:^|[^0-9])0*{re.escape(target)}(?:$|[^0-9])")
        for cv in canvases:
            cleaned = re.sub(r"^\s*\d+[a-z]\.\s*", "", cv.label.lower())
            if num_pat.search(cleaned):
                return cv

    return None


def match_folio_to_canvas_with_crop(
    folio: str,
    canvases: Sequence[IIIFCanvas],
    *,
    bifolium_split: bool = False,
) -> tuple[IIIFCanvas | None, str | None]:
    """Match a folio/page to an IIIF canvas, returning ``(canvas, crop_half)``.

    When ``bifolium_split=True``, DigiVatLib bifolium labels like ``'12-1'`` or
    ``'30-15'`` match the left half (``crop_half='left'``) for ``'12'`` and the
    right half (``crop_half='right'``) for ``'1'``, while single-page canvases
    like ``'13'`` return ``crop_half=None``.
    """
    if bifolium_split:
        target = normalize_folio_key(folio)
        if target:
            # First check exact single-page canvases (e.g. '13', '14')
            for cv in canvases:
                lbl = (cv.label or "").strip()
                if "-" not in lbl and normalize_folio_key(lbl) == target:
                    return cv, None
            # Next check bifolium spreads like '12-1' or '2-11'
            for cv in canvases:
                m = re.match(r"^\s*0*(\d+[rv]?)\s*-\s*0*(\d+[rv]?)\s*$", (cv.label or "").strip(), re.IGNORECASE)
                if not m:
                    continue
                left_key = normalize_folio_key(m.group(1))
                right_key = normalize_folio_key(m.group(2))
                if target == left_key:
                    return cv, "left"
                if target == right_key:
                    return cv, "right"
    return match_folio_to_canvas(folio, canvases), None


# ---------------------------------------------------------------------------
# INTF NTVMR API fetchers & manuscript downloader
# ---------------------------------------------------------------------------


def _page_matches_filter(folio_label: str, page_filter: str) -> bool:
    flt = (page_filter or "all").lower()
    if flt == "all":
        return True
    key = normalize_folio_key(folio_label)
    raw = (folio_label or "").strip().lower()
    if flt == "verso_only":
        return key.endswith("v") or raw.endswith("v") or "verso" in raw
    if flt == "recto_only":
        return key.endswith("r") or raw.endswith("r") or "recto" in raw
    return True


def _extract_ntvmr_page_list(data: Any) -> list[dict[str, Any]]:
    """Unwrap nested NTVMR JSON response structures (including ``data.manuscript``) into page dicts."""
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = data["data"]

    raw_pages: Any = None
    if isinstance(data, list):
        raw_pages = data
    elif isinstance(data, dict):
        if "manuscripts" in data and isinstance(data["manuscripts"], dict):
            ms_node = data["manuscripts"].get("manuscript") or data["manuscripts"]
            if isinstance(ms_node, list) and ms_node:
                ms_node = ms_node[0]
            if isinstance(ms_node, dict):
                pages_node = ms_node.get("pages") or ms_node.get("page")
                if isinstance(pages_node, dict) and "page" in pages_node:
                    raw_pages = pages_node["page"]
                else:
                    raw_pages = pages_node
        if raw_pages is None and "manuscript" in data:
            ms_node = data["manuscript"]
            if isinstance(ms_node, list) and ms_node:
                ms_node = ms_node[0]
            if isinstance(ms_node, dict):
                pages_node = ms_node.get("pages")
                if isinstance(pages_node, dict) and "page" in pages_node:
                    raw_pages = pages_node["page"]
                elif pages_node is not None:
                    raw_pages = pages_node
                else:
                    raw_pages = ms_node.get("page")
        if raw_pages is None and "pages" in data:
            pages_node = data["pages"]
            if isinstance(pages_node, dict) and "page" in pages_node:
                raw_pages = pages_node["page"]
            else:
                raw_pages = pages_node
        if raw_pages is None and "page" in data:
            raw_pages = data["page"]

    if isinstance(raw_pages, dict):
        raw_pages = [raw_pages]
    if not isinstance(raw_pages, list):
        return []
    return [p for p in raw_pages if isinstance(p, dict)]


def _is_protected_or_csntm_image(item: dict[str, Any]) -> bool:
    """Return True if an NTVMR image entry is CSNTM-restricted or a protected placeholder."""
    if item.get("protected") is True or str(item.get("protected", "")).lower() == "true":
        return True
    src = str(
        item.get("source", "")
        or item.get("provider", "")
        or item.get("repository", "")
        or item.get("attribution", "")
    ).lower()
    if "csntm" in src:
        return True
    for k in ("uri", "url", "imageURL", "imageUrl", "webFriendlyURL", "iiif"):
        val = str(item.get(k) or "").lower()
        if _is_csntm_url(val) or "protected1.png" in val or "protected2.png" in val or "/images/protected" in val:
            return True
    return False


def _pick_non_csntm_image_urls(page_obj: dict[str, Any], doc_id: int, page_id: str) -> tuple[str | None, tuple[str, ...]]:
    """Extract ``(primary_url, fallback_urls)`` preferring NTVMR ``webFriendlyURL`` over 404-prone ``full`` URIs."""
    candidates: list[str] = []

    def _add(u: str | None) -> None:
        if not isinstance(u, str):
            return
        u = u.strip()
        if not u.startswith(("http://", "https://")):
            return
        if _is_csntm_url(u) or "protected1.png" in u.lower() or "protected2.png" in u.lower() or "/images/protected" in u.lower():
            return
        # On ntmss.info, /images/webfriendly/ reliably serves HTTP 200 whereas /images/full/ often 404s.
        if "ntmss.info/images/full/" in u:
            wf = u.replace("ntmss.info/images/full/", "ntmss.info/images/webfriendly/")
            if wf not in candidates:
                candidates.append(wf)
        if u not in candidates:
            candidates.append(u)

    # Top-level direct URLs if present
    for k in ("webFriendlyURL", "imageURL", "imageUrl", "image_url", "zoomUrl", "iiifUrl", "url", "uri"):
        _add(page_obj.get(k))

    img_field = page_obj.get("image") or page_obj.get("images")
    if isinstance(img_field, dict) and "image" in img_field:
        img_field = img_field["image"]
    if isinstance(img_field, dict):
        img_field = [img_field]

    has_open_image_id = False
    if isinstance(img_field, list):
        for item in img_field:
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict):
                if _is_protected_or_csntm_image(item):
                    continue
                before = len(candidates)
                # Prefer webFriendlyURL first, then uri/url
                for k in ("webFriendlyURL", "iiif", "uri", "url", "imageURL", "imageUrl"):
                    _add(item.get(k))
                if len(candidates) == before and (item.get("imageID") or item.get("imageId")):
                    has_open_image_id = True

    if candidates:
        return candidates[0], tuple(candidates[1:])

    if (
        has_open_image_id
        or page_obj.get("hasImage") is True
        or page_obj.get("ntvmrImage") is True
        or page_obj.get("imageID")
        or page_obj.get("imageId")
    ):
        return f"{NTVMR_BASE}/image/get/?docID={doc_id}&pageID={page_id}", ()
    return None, ()


def _pick_non_csntm_image_url(page_obj: dict[str, Any], doc_id: int, page_id: str) -> str | None:
    """Backward-compatible wrapper returning only the primary open non-CSNTM image URL."""
    primary, _ = _pick_non_csntm_image_urls(page_obj, doc_id, page_id)
    return primary


def fetch_ntvmr_manuscript_pages(
    doc_id: int,
    *,
    session=None,
    delay_sec: float = 1.0,
    page_filter: str = "all",
) -> list[NTVMRPage]:
    """Query INTF NTVMR page metadata for ``doc_id`` (JSON with XML fallback).

    NOTE: NTVMR rejects ``detail=page`` by returning an HTTP 200 HTML API help page;
    omitting ``detail`` returns full page/image/transcription JSON metadata.
    """
    sess = session or _create_http_session()
    url = f"{NTVMR_BASE}/metadata/manuscript/get/?docID={int(doc_id)}&format=json"
    if delay_sec > 0:
        time.sleep(delay_sec)
    resp = _http_get(sess, url)
    _check_status(resp, url)
    raw_text = _resp_text(resp).strip()

    low_head = raw_text[:200].lower()
    if low_head.startswith(("<!doctype html", "<html")):
        raise RuntimeError(
            f"NTVMR returned HTML help/error page instead of JSON/XML for docID={doc_id} ({url})"
        )

    pages: list[NTVMRPage] = []

    if raw_text.startswith("{") or raw_text.startswith("["):
        data = json.loads(raw_text)
        raw_pages = _extract_ntvmr_page_list(data)
        for p in raw_pages:
            pid = str(p.get("pageID") or p.get("pageId") or p.get("id") or "").strip()
            if not pid:
                continue
            folio = str(p.get("folio") or p.get("pageName") or p.get("name") or pid).strip()
            if not _page_matches_filter(folio, page_filter):
                continue
            img_url, fb_urls = _pick_non_csntm_image_urls(p, int(doc_id), pid)
            tei_url = f"{NTVMR_BASE}/transcript/get/?docID={int(doc_id)}&pageID={pid}&format=teiraw"
            has_tr = bool(
                p.get("transcriptions")
                or p.get("hasTranscription")
                or p.get("transcript")
            )
            meta = {str(k): str(v) for k, v in p.items() if isinstance(v, (str, int, float, bool))}
            pages.append(
                NTVMRPage(
                    doc_id=int(doc_id),
                    page_id=pid,
                    folio=folio,
                    image_url=img_url,
                    fallback_urls=fb_urls,
                    tei_url=tei_url,
                    has_transcription=has_tr,
                    metadata=meta,
                )
            )
        return pages

    # XML fallback if NTVMR returns XML despite format=json
    root, _ = _parse_xml_root(raw_text.encode("utf-8"))
    for p_el in root.iter():
        tag = p_el.tag.split("}")[-1].lower()
        if tag != "page":
            continue
        pid = str(p_el.attrib.get("pageID") or p_el.attrib.get("id") or "").strip()
        if not pid:
            continue
        folio = str(p_el.attrib.get("folio") or p_el.attrib.get("pageName") or pid).strip()
        if not _page_matches_filter(folio, page_filter):
            continue
        img_url = None
        fb_list: list[str] = []
        for child in p_el:
            ctag = child.tag.split("}")[-1].lower()
            if ctag == "image":
                src = (child.attrib.get("source") or "").lower()
                uri = child.attrib.get("webFriendlyURL") or child.attrib.get("uri") or child.attrib.get("url")
                if uri and "csntm" not in src and not _is_csntm_url(uri) and "/images/protected" not in uri.lower():
                    if img_url is None:
                        img_url = uri
                    else:
                        fb_list.append(uri)
        tei_url = f"{NTVMR_BASE}/transcript/get/?docID={int(doc_id)}&pageID={pid}&format=teiraw"
        pages.append(
            NTVMRPage(
                doc_id=int(doc_id),
                page_id=pid,
                folio=folio,
                image_url=img_url,
                fallback_urls=tuple(fb_list),
                tei_url=tei_url,
                has_transcription=True,
                metadata=dict(p_el.attrib),
            )
        )

    return pages


def fetch_ntvmr_page_tei(
    doc_id: int,
    page_id: str,
    *,
    session=None,
    delay_sec: float = 0.0,
) -> str:
    """Fetch raw TEI XML transcription for a single NTVMR page."""
    sess = session or _create_http_session()
    url = f"{NTVMR_BASE}/transcript/get/?docID={int(doc_id)}&pageID={page_id}&format=teiraw"
    if delay_sec > 0:
        time.sleep(delay_sec)
    resp = _http_get(sess, url)
    _check_status(resp, url)
    return _resp_text(resp)


def _write_single_folio_tei(
    page_id: str,
    page_lines,
    out_path: Path,
    *,
    source_format: str = "intf",
) -> Path:
    """Serialize one page's ``TranscriptionLine`` objects into a clean per-folio TEI file."""
    tei_ns = TEI_NS
    ET.register_namespace("", tei_ns)
    tei = ET.Element(f"{{{tei_ns}}}TEI")
    tei.text = "\n  "
    text_el = ET.SubElement(tei, f"{{{tei_ns}}}text")
    text_el.text = "\n    "
    text_el.tail = "\n"
    body = ET.SubElement(text_el, f"{{{tei_ns}}}body")
    body.tail = "\n  "

    if source_format == "epidoc":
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
        tail_ws = "\n      " if source_format == "epidoc" else "\n    "
        lb.tail = ln.raw_text + (tail_ws if idx == len(page_lines) - 1 else indent_ws)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        ET.ElementTree(tei).write(tmp_path, encoding="utf-8", xml_declaration=True)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def _cleanup_orphan_xmls_for_manuscript(
    manuscript_id: str,
    images_dir: Path,
    tei_dir: Path,
) -> int:
    """Remove any ``<manuscript_id>_*.xml`` files lacking a paired image in ``images_dir``."""
    image_stems = {
        p.stem
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    } if images_dir.exists() else set()

    removed = 0
    if not tei_dir.exists():
        return 0

    for xml_path in tei_dir.glob(f"{manuscript_id}_*.xml"):
        if xml_path.stem not in image_stems:
            xml_path.unlink(missing_ok=True)
            removed += 1
    return removed


def _classify_figshare_side(filename: str) -> str:
    """Classify an Oxford SDS Figshare image filename into ``'r'``, ``'v'``, or ``'all'``."""
    low = (filename or "").lower()
    if "→" in low or "recto" in low or re.search(r"\.a\.", low) or re.search(r"(?:fol\.?|f)?\d+r\b", low):
        return "r"
    if "↓" in low or "verso" in low or "back" in low or re.search(r"\.b\.", low) or re.search(r"(?:fol\.?|f)?\d+v\b", low):
        return "v"
    return "all"


def _is_bw_figshare_filename(filename: str) -> bool:
    low = (filename or "").lower()
    return bool(re.search(r"(?:^|[\s._-])bw(?:[\s._-]|$)", low) or "b&w" in low or "grayscale" in low)


def _select_best_figshare_images_by_side(article_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Select the highest-resolution color Figshare image file per side (``'r'``, ``'v'``, or ``'all'``)."""
    raw_files = article_json.get("files") or []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for f in raw_files:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name", ""))
        mime = str(f.get("mimetype", "")).lower()
        if not (mime.startswith("image/") or name.lower().endswith(IMAGE_EXTENSIONS)):
            continue
        if not f.get("download_url"):
            continue
        side = _classify_figshare_side(name)
        grouped.setdefault(side, []).append(f)

    chosen: dict[str, dict[str, Any]] = {}
    for side, items in grouped.items():
        color_items = [it for it in items if not _is_bw_figshare_filename(str(it.get("name", "")))]
        pool = color_items if color_items else items
        # Prefer largest file size (full high-res scan over 100 KB legacy thumbnails)
        pool.sort(key=lambda it: (int(it.get("size") or 0), str(it.get("name", ""))), reverse=True)
        chosen[side] = pool[0]
    return chosen


def _fetch_figshare_article_json(article_id: int, sess) -> dict[str, Any]:
    api_url = f"https://api.figshare.com/v2/articles/{int(article_id)}"
    resp = _http_get(sess, api_url)
    _check_status(resp, api_url)
    return _resp_json(resp)


def download_ntvmr_manuscript(
    entry: dict[str, Any],
    images_out_dir: str | Path,
    tei_out_dir: str | Path,
    *,
    stage: str = "stage_b",
    max_width: int = 2400,
    jpeg_quality: int = 92,
    delay_sec: float = 1.0,
    session=None,
    overwrite: bool = False,
) -> ManuscriptDownloadReport:
    """Download paired folio images + TEI XML for one cataloged manuscript.

    Supports:
    - Master GitHub TEI split per page paired against a IIIF manifest (e.g. ``GA05`` Bezae)
    - Per-page NTVMR TEI paired against open IIIF canvases (including DigiVatLib bifolium
      splitting for ``P72``), NTVMR ``webFriendlyURL`` open images, or Oxford SDS Figshare
      recto/verso scans (hybrid NTVMR+Figshare for Oxyrhynchus NT fragments).
    """
    ms_id = str(entry["manuscript_id"])
    img_dir = Path(images_out_dir)
    tei_dir = Path(tei_out_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    tei_dir.mkdir(parents=True, exist_ok=True)

    sess = session or _create_http_session()
    max_folios = entry.get("max_folios")
    page_filter = str(entry.get("page_filter", "all") or "all")
    iiif_url = entry.get("iiif_manifest")
    bifolium_split = bool(entry.get("bifolium_split", False))
    tei_github_raw = entry.get("tei_github_raw")
    figshare_article_id = entry.get("figshare_article_id")
    src_parts = []
    if tei_github_raw:
        src_parts.append("GitHub TEI")
    if iiif_url:
        src_parts.append("IIIF")
    if figshare_article_id is not None:
        src_parts.append(f"Figshare:{figshare_article_id}")
    if not tei_github_raw:
        src_parts.append("NTVMR")
    source_desc = " + ".join(src_parts)

    report = ManuscriptDownloadReport(
        manuscript_id=ms_id,
        stage=stage,
        source=source_desc,
    )

    canvases: list[IIIFCanvas] = []
    if iiif_url:
        try:
            resp = _http_get(sess, iiif_url)
            _check_status(resp, iiif_url)
            canvases = parse_iiif_manifest(_resp_json(resp))
            report.notes.append(f"Loaded {len(canvases)} IIIF canvases from {iiif_url}")
        except Exception as exc:
            report.errors.append(f"IIIF manifest error ({iiif_url}): {exc}")

    figshare_by_side: dict[str, dict[str, Any]] = {}
    if figshare_article_id is not None:
        try:
            art_json = _fetch_figshare_article_json(int(figshare_article_id), sess)
            figshare_by_side = _select_best_figshare_images_by_side(art_json)
            report.notes.append(
                f"Figshare {figshare_article_id}: sides={sorted(figshare_by_side.keys())}"
            )
        except Exception as exc:
            report.errors.append(f"Figshare error (article={figshare_article_id}): {exc}")

    # Path A: Master TEI XML from GitHub (e.g., Codex Bezae ITSEE) + IIIF / NTVMR images
    if tei_github_raw:
        try:
            resp = _http_get(sess, tei_github_raw)
            _check_status(resp, tei_github_raw)
            master_bytes = _resp_bytes(resp)
            fmt = detect_tei_format(master_bytes)
            pages_map = split_tei_by_page(
                master_bytes,
                manuscript_id=ms_id,
                source_format=fmt if fmt in ("itsee", "intf", "epidoc") else "auto",
            )
        except Exception as exc:
            report.errors.append(f"Master TEI error ({tei_github_raw}): {exc}")
            return report

        ntvmr_fallback_pages: dict[str, NTVMRPage] = {}
        if not canvases and entry.get("ntvmr_doc_id") is not None:
            try:
                for npage in fetch_ntvmr_manuscript_pages(
                    int(entry["ntvmr_doc_id"]),
                    session=sess,
                    delay_sec=delay_sec,
                    page_filter=page_filter,
                ):
                    ntvmr_fallback_pages[normalize_folio_key(npage.folio)] = npage
            except Exception as exc:
                report.errors.append(f"NTVMR fallback metadata error: {exc}")

        paired_candidates: list[tuple[str, list[Any], str, tuple[str, ...], str | None]] = []
        for raw_folio, page_lines in pages_map.items():
            if not page_lines or not _page_matches_filter(raw_folio, page_filter):
                continue
            matched_canvas, crop_half = (
                match_folio_to_canvas_with_crop(raw_folio, canvases, bifolium_split=bifolium_split)
                if canvases
                else (None, None)
            )
            if matched_canvas is not None:
                paired_candidates.append(
                    (raw_folio, page_lines, matched_canvas.image_url, matched_canvas.fallback_urls, crop_half)
                )
            else:
                npage = ntvmr_fallback_pages.get(normalize_folio_key(raw_folio))
                if npage and npage.image_url:
                    paired_candidates.append((raw_folio, page_lines, npage.image_url, npage.fallback_urls, None))

        selected = select_evenly_spaced(paired_candidates, max_folios)
        used_stems: set[str] = set()
        for raw_folio, page_lines, primary_url, fb_urls, crop_half in selected:
            base_stem = sanitize_folio_id(raw_folio)
            folio_stem = base_stem
            idx_suffix = 2
            while folio_stem in used_stems:
                folio_stem = f"{base_stem}-{idx_suffix}"
                idx_suffix += 1
            used_stems.add(folio_stem)

            img_out = img_dir / f"{ms_id}_{folio_stem}.jpg"
            tei_out = tei_dir / f"{ms_id}_{folio_stem}.xml"
            try:
                _, did_dl = download_and_resize_image(
                    primary_url,
                    img_out,
                    max_width=max_width,
                    jpeg_quality=jpeg_quality,
                    session=sess,
                    fallback_urls=fb_urls,
                    crop_half=crop_half,
                    overwrite=overwrite,
                )
                if did_dl:
                    report.images_downloaded += 1
                    if delay_sec > 0:
                        time.sleep(delay_sec)
                else:
                    report.images_skipped += 1

                _write_single_folio_tei(
                    raw_folio,
                    page_lines,
                    tei_out,
                    source_format="intf" if fmt == "itsee" else fmt,
                )
                report.tei_files_written += 1
                report.paired_folios += 1
            except Exception as exc:
                report.errors.append(f"{ms_id} {raw_folio}: {exc}")

        orphans = _cleanup_orphan_xmls_for_manuscript(ms_id, img_dir, tei_dir)
        if orphans:
            report.notes.append(f"Cleaned {orphans} orphan XML file(s)")
        return report

    # Path B: Per-page NTVMR API (+ optional IIIF image / bifolium crop / Figshare fallback)
    doc_id = entry.get("ntvmr_doc_id")
    if doc_id is None:
        report.errors.append(f"{ms_id}: neither tei_github_raw nor ntvmr_doc_id configured")
        return report

    try:
        ntvmr_pages = fetch_ntvmr_manuscript_pages(
            int(doc_id),
            session=sess,
            delay_sec=delay_sec,
            page_filter=page_filter,
        )
    except Exception as exc:
        report.errors.append(f"NTVMR page list failed (docID={doc_id}): {exc}")
        return report

    # Prefer pages whose metadata advertises transcriptions so we don't waste quota on flyleaves
    transcribed_pages = [p for p in ntvmr_pages if p.has_transcription]
    page_pool = transcribed_pages if transcribed_pages else ntvmr_pages

    candidates: list[tuple[NTVMRPage, str, tuple[str, ...], str | None]] = []
    for p in page_pool:
        matched_canvas, crop_half = (
            match_folio_to_canvas_with_crop(p.folio, canvases, bifolium_split=bifolium_split)
            if canvases
            else (None, None)
        )
        fb: list[str] = []
        primary: str | None = None

        if matched_canvas is not None:
            primary = matched_canvas.image_url
            fb.extend(matched_canvas.fallback_urls)
            if p.image_url and p.image_url not in fb and p.image_url != primary:
                fb.append(p.image_url)
            for u in p.fallback_urls:
                if u not in fb and u != primary:
                    fb.append(u)
        elif p.image_url:
            primary = p.image_url
            fb.extend(p.fallback_urls)

        # Hybrid Oxford SDS Figshare fallback for recto/verso Oxyrhynchus NT fragments
        if figshare_by_side:
            fkey = normalize_folio_key(p.folio)
            side = "r" if fkey.endswith("r") else ("v" if fkey.endswith("v") else "all")
            fig_item = figshare_by_side.get(side)
            if fig_item is None and side == "all":
                fig_item = figshare_by_side.get("all") or figshare_by_side.get("r")
            if fig_item is not None:
                fig_url = str(fig_item["download_url"])
                if primary is None:
                    primary = fig_url
                    crop_half = None
                elif fig_url not in fb and fig_url != primary:
                    fb.append(fig_url)

        if primary:
            candidates.append((p, primary, tuple(fb), crop_half))

    selected = select_evenly_spaced(candidates, max_folios)
    selected_ids = {p.page_id for p, _, _, _ in selected}
    overflow = [item for item in candidates if item[0].page_id not in selected_ids]
    queue = list(selected) + overflow

    used_stems: set[str] = set()
    target_count = max_folios if (isinstance(max_folios, int) and max_folios > 0) else len(selected)
    attempts = 0
    max_attempts = max(len(selected), target_count * 3) if target_count else len(queue)

    for npage, primary_url, fb_urls, crop_half in queue:
        if report.paired_folios >= target_count or attempts >= max_attempts:
            break
        attempts += 1

        base_stem = sanitize_folio_id(npage.folio)
        folio_stem = base_stem
        idx_suffix = 2
        while folio_stem in used_stems:
            folio_stem = f"{base_stem}-{idx_suffix}"
            idx_suffix += 1

        img_out = img_dir / f"{ms_id}_{folio_stem}.jpg"
        tei_out = tei_dir / f"{ms_id}_{folio_stem}.xml"

        try:
            # Fetch TEI first so empty/missing NTVMR transcripts skip image bandwidth cleanly
            if tei_out.exists() and tei_out.stat().st_size > 0 and not overwrite:
                tei_text = tei_out.read_text(encoding="utf-8")
            else:
                tei_text = fetch_ntvmr_page_tei(
                    int(doc_id),
                    npage.page_id,
                    session=sess,
                    delay_sec=delay_sec,
                )

            parsed_lines = parse_tei_diplomatic_xml(
                tei_text.encode("utf-8"),
                manuscript_id=ms_id,
                source_format="auto",
            )
            if not parsed_lines:
                report.notes.append(f"Skipped {ms_id} {npage.folio} (pageID={npage.page_id}): empty TEI")
                continue

            _, did_dl = download_and_resize_image(
                primary_url,
                img_out,
                max_width=max_width,
                jpeg_quality=jpeg_quality,
                session=sess,
                fallback_urls=fb_urls,
                crop_half=crop_half,
                overwrite=overwrite,
            )
            if did_dl:
                report.images_downloaded += 1
                if delay_sec > 0:
                    time.sleep(delay_sec)
            else:
                report.images_skipped += 1

            tmp_tei = tei_out.with_name(tei_out.name + ".tmp")
            try:
                tmp_tei.write_text(tei_text, encoding="utf-8")
                tmp_tei.replace(tei_out)
            finally:
                if tmp_tei.exists():
                    tmp_tei.unlink(missing_ok=True)

            used_stems.add(folio_stem)
            report.tei_files_written += 1
            report.paired_folios += 1
        except Exception as exc:
            report.errors.append(f"{ms_id} {npage.folio}: {exc}")

    orphans = _cleanup_orphan_xmls_for_manuscript(ms_id, img_dir, tei_dir)
    if orphans:
        report.notes.append(f"Cleaned {orphans} orphan XML file(s)")

    return report


# ---------------------------------------------------------------------------
# Oxford SDS Figshare + papyri.info (DCLP / DDbDP) helpers
# ---------------------------------------------------------------------------


def _folio_stem_from_filename(filename: str, index: int) -> str:
    low = filename.lower()
    m = re.search(r"(?:fol\.?|f)?(\d+)\s*(recto|verso|[rv])\b", low)
    if m:
        side = m.group(2)[0]
        return sanitize_folio_id(f"f{int(m.group(1))}{side}")
    if "verso" in low or "↓" in low or "back" in low or ".b." in low:
        return f"f{index + 1}v"
    if "recto" in low or "→" in low or ".a." in low:
        return f"f{index + 1}r"
    return f"f{index + 1}"


def fetch_oxford_sds_figshare_images(
    article_id: int,
    out_dir: str | Path,
    *,
    manuscript_id: str,
    max_folios: int | None = None,
    max_width: int = 2400,
    jpeg_quality: int = 92,
    delay_sec: float = 0.5,
    session=None,
    overwrite: bool = False,
    deduplicate_by_side: bool = True,
) -> list[Path]:
    """Download public image files for an Oxford SDS Figshare article via Figshare API v2."""
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    sess = session or _create_http_session()

    article = _fetch_figshare_article_json(int(article_id), sess)

    if deduplicate_by_side:
        by_side = _select_best_figshare_images_by_side(article)
        saved: list[Path] = []
        for side in ("r", "v", "all"):
            if side not in by_side:
                continue
            f = by_side[side]
            stem = "r" if side in ("r", "all") else "v"
            out_path = dest_dir / f"{manuscript_id}_{stem}.jpg"
            path, did_dl = download_and_resize_image(
                str(f["download_url"]),
                out_path,
                max_width=max_width,
                jpeg_quality=jpeg_quality,
                session=sess,
                overwrite=overwrite,
            )
            if did_dl and delay_sec > 0:
                time.sleep(delay_sec)
            saved.append(path)
        return saved

    raw_files = article.get("files") or []
    img_entries: list[dict[str, Any]] = []
    for f in raw_files:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name", ""))
        mime = str(f.get("mimetype", "")).lower()
        if mime.startswith("image/") or name.lower().endswith(IMAGE_EXTENSIONS):
            if f.get("download_url"):
                img_entries.append(f)

    img_entries.sort(key=lambda item: str(item.get("name", "")))
    chosen = select_evenly_spaced(img_entries, max_folios)

    saved = []
    used_stems: set[str] = set()
    for idx, f in enumerate(chosen):
        base_stem = _folio_stem_from_filename(str(f.get("name", "")), idx)
        folio_stem = base_stem
        suffix = 2
        while folio_stem in used_stems:
            folio_stem = f"{base_stem}-{suffix}"
            suffix += 1
        used_stems.add(folio_stem)

        out_path = dest_dir / f"{manuscript_id}_{folio_stem}.jpg"
        path, did_dl = download_and_resize_image(
            str(f["download_url"]),
            out_path,
            max_width=max_width,
            jpeg_quality=jpeg_quality,
            session=sess,
            overwrite=overwrite,
        )
        if did_dl and delay_sec > 0:
            time.sleep(delay_sec)
        saved.append(path)

    return saved


def fetch_idp_epidoc_xml(
    idp_rel_path: str,
    out_path: str | Path,
    *,
    session=None,
    overwrite: bool = False,
) -> Path:
    """Download an EpiDoc TEI XML file from ``papyri/idp.data`` on GitHub."""
    dest = Path(out_path)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    sess = session or _create_http_session()
    rel = idp_rel_path.lstrip("/")
    url = f"https://raw.githubusercontent.com/papyri/idp.data/master/{rel}"
    resp = _http_get(sess, url)
    _check_status(resp, url)
    xml_bytes = _resp_bytes(resp)

    tmp_path = dest.with_name(dest.name + ".tmp")
    try:
        tmp_path.write_bytes(xml_bytes)
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


def download_dclp_entry(
    entry: dict[str, Any],
    images_out_dir: str | Path,
    tei_out_dir: str | Path,
    *,
    stage: str = "stage_b",
    max_width: int = 2400,
    jpeg_quality: int = 92,
    delay_sec: float = 0.5,
    session=None,
    overwrite: bool = False,
) -> ManuscriptDownloadReport:
    """Download an Oxford SDS Figshare + DCLP/DDbDP EpiDoc entry strictly as verified pairs.

    Fetches & parses the EpiDoc XML FIRST: if the edition contains 0 diplomatic lines,
    records an error and downloads zero orphan images. Deduplicates Figshare scans by side
    (preferring largest color image) and pairs recto/verso sides 1-to-1.
    """
    ms_id = str(entry["manuscript_id"])
    img_dir = Path(images_out_dir)
    tei_dir = Path(tei_out_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    tei_dir.mkdir(parents=True, exist_ok=True)

    sess = session or _create_http_session()
    article_id = entry.get("figshare_article_id")
    idp_rel_path = entry.get("idp_rel_path")

    src_parts = []
    if article_id is not None:
        src_parts.append(f"Figshare:{article_id}")
    if idp_rel_path:
        src_parts.append("IDP/DCLP")

    report = ManuscriptDownloadReport(
        manuscript_id=ms_id,
        stage=stage,
        source=" + ".join(src_parts) or "DCLP",
    )

    if not idp_rel_path:
        report.errors.append(f"{ms_id}: no idp_rel_path configured (refusing to download orphan images)")
        return report

    # Step 1: Fetch & validate XML edition BEFORE downloading any images
    rel = idp_rel_path.lstrip("/")
    url = f"https://raw.githubusercontent.com/papyri/idp.data/master/{rel}"
    try:
        resp = _http_get(sess, url)
        _check_status(resp, url)
        xml_bytes = _resp_bytes(resp)
        pages_map = split_tei_by_page(xml_bytes, manuscript_id=ms_id, source_format="epidoc")
        non_empty_pages = {k: v for k, v in pages_map.items() if v}
        total_lines = sum(len(v) for v in non_empty_pages.values())
        if total_lines == 0:
            report.errors.append(f"Empty EpiDoc edition (0 diplomatic lines) in {idp_rel_path}")
            return report
    except Exception as exc:
        report.errors.append(f"IDP XML error ({idp_rel_path}): {exc}")
        return report

    # Step 2: Select highest-resolution color Figshare image per side (if configured)
    if article_id is None:
        out_xml = tei_dir / f"{ms_id}_f1.xml"
        tmp_xml = out_xml.with_name(out_xml.name + ".tmp")
        try:
            tmp_xml.write_bytes(xml_bytes)
            tmp_xml.replace(out_xml)
        finally:
            if tmp_xml.exists():
                tmp_xml.unlink(missing_ok=True)
        report.tei_files_written = 1
        report.notes.append(f"XML saved ({out_xml.name}); awaiting paired image")
        return report

    try:
        article = _fetch_figshare_article_json(int(article_id), sess)
        by_side = _select_best_figshare_images_by_side(article)
    except Exception as exc:
        report.errors.append(f"Figshare error (article={article_id}): {exc}")
        return report

    if not by_side:
        report.errors.append(f"Figshare article {article_id} contains no image files")
        return report

    # Step 3: Pair XML sides (r/v or single page "1") with Figshare sides 1-to-1
    pair_plan: list[tuple[str, list[Any], dict[str, Any]]] = []
    has_rv_xml = any(k in ("r", "v") for k in non_empty_pages)
    if has_rv_xml:
        for side in ("r", "v"):
            if side in non_empty_pages and side in by_side:
                pair_plan.append((side, non_empty_pages[side], by_side[side]))
        # Fallback if XML labelled a single side 'r' or 'v' but Figshare named its image 'all'
        if not pair_plan and "all" in by_side:
            first_side = next(iter(non_empty_pages))
            pair_plan.append((first_side, non_empty_pages[first_side], by_side["all"]))
        elif not pair_plan and len(non_empty_pages) == 1:
            first_side = next(iter(non_empty_pages))
            first_img = by_side.get("r") or by_side.get("v") or next(iter(by_side.values()))
            pair_plan.append((first_side, non_empty_pages[first_side], first_img))
    else:
        # Single-page edition ("1" or fragment): combine lines and pair with primary front/recto scan
        combined_lines = [ln for p_lines in non_empty_pages.values() for ln in p_lines]
        primary_img = by_side.get("r") or by_side.get("all") or next(iter(by_side.values()))
        pair_plan.append(("r", combined_lines, primary_img))

    if not pair_plan:
        report.errors.append(
            f"No matching sides between XML {sorted(non_empty_pages.keys())} and Figshare {sorted(by_side.keys())}"
        )
        return report

    for stem_suffix, page_lines, img_entry in pair_plan:
        img_out = img_dir / f"{ms_id}_{stem_suffix}.jpg"
        tei_out = tei_dir / f"{ms_id}_{stem_suffix}.xml"
        try:
            _, did_dl = download_and_resize_image(
                str(img_entry["download_url"]),
                img_out,
                max_width=max_width,
                jpeg_quality=jpeg_quality,
                session=sess,
                overwrite=overwrite,
            )
            if did_dl:
                report.images_downloaded += 1
                if delay_sec > 0:
                    time.sleep(delay_sec)
            else:
                report.images_skipped += 1

            # If the edition had a single unsplit page, preserve original EpiDoc XML verbatim when lines match,
            # otherwise write a clean per-side TEI XML with exact line stream.
            if not has_rv_xml and len(non_empty_pages) == 1:
                tmp_tei = tei_out.with_name(tei_out.name + ".tmp")
                try:
                    tmp_tei.write_bytes(xml_bytes)
                    tmp_tei.replace(tei_out)
                finally:
                    if tmp_tei.exists():
                        tmp_tei.unlink(missing_ok=True)
            else:
                _write_single_folio_tei(
                    stem_suffix,
                    page_lines,
                    tei_out,
                    source_format="epidoc",
                )
            report.tei_files_written += 1
            report.paired_folios += 1
        except Exception as exc:
            report.errors.append(f"{ms_id}_{stem_suffix}: {exc}")

    orphans = _cleanup_orphan_xmls_for_manuscript(ms_id, img_dir, tei_dir)
    if orphans:
        report.notes.append(f"Cleaned {orphans} orphan XML file(s)")
    return report


def _extract_year_int(val: str | None) -> int | None:
    if not val:
        return None
    m = re.match(r"^\s*(-?\d{1,4})", str(val))
    if not m:
        return None
    return int(m.group(1))


def discover_dclp_christian_papyri(
    idp_repo_dir: str | Path,
    *,
    min_year: int = 100,
    max_year: int = 400,
    min_lines: int = 3,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Scan a local ``papyri/idp.data`` checkout for 2nd-4th c. CE Christian Greek EpiDoc files."""
    repo = Path(idp_repo_dir)
    if not repo.exists():
        return []

    search_roots = [repo / "DCLP", repo / "DDbDP", repo / "DDB_EpiDoc_XML"]
    xml_files: list[Path] = []
    for root_dir in search_roots:
        if root_dir.exists():
            xml_files.extend(sorted(root_dir.rglob("*.xml")))
    if not xml_files:
        xml_files = sorted(repo.rglob("*.xml"))

    results: list[dict[str, Any]] = []
    kw_pat = re.compile("|".join(re.escape(k) for k in CHRISTIAN_KEYWORDS), re.IGNORECASE)

    for xml_path in xml_files:
        try:
            raw_bytes = xml_path.read_bytes()
            root, _ = _parse_xml_root(raw_bytes)
        except Exception:
            continue

        xml_lang_attr = "{http://www.w3.org/XML/1998/namespace}lang"
        langs = {
            el.attrib[xml_lang_attr].lower()
            for el in root.iter()
            if xml_lang_attr in el.attrib
        }
        if langs and not any(lg.startswith("grc") or lg == "el" for lg in langs):
            continue

        years: list[int] = []
        for el in root.iter():
            tag = el.tag.split("}")[-1].lower()
            if tag in ("origdate", "date"):
                for attr in ("notBefore", "notAfter", "when"):
                    y = _extract_year_int(el.attrib.get(attr))
                    if y is not None:
                        years.append(y)
        if not years:
            continue
        yr_min, yr_max = min(years), max(years)
        if yr_max < min_year or yr_min > max_year:
            continue

        header_text_parts: list[str] = []
        title = ""
        tm_id: int | None = None
        image_urls: list[str] = []

        for el in root.iter():
            tag = el.tag.split("}")[-1].lower()
            if tag == "title" and not title:
                title = "".join(el.itertext()).strip()
            if tag in ("title", "term", "keywords", "summary", "note", "head"):
                txt = "".join(el.itertext()).strip()
                if txt:
                    header_text_parts.append(txt)
            if tag == "idno" and el.attrib.get("type", "").upper() == "TM":
                tm_raw = "".join(el.itertext()).strip()
                if tm_raw.isdigit():
                    tm_id = int(tm_raw)
            if tag == "graphic" and el.attrib.get("url"):
                image_urls.append(el.attrib["url"])

        combined_meta = " ".join(header_text_parts)
        if not kw_pat.search(combined_meta):
            continue

        # Skip metadata-only stub records with no transcribed Greek lines
        if min_lines > 0:
            try:
                parsed = parse_tei_diplomatic_xml(raw_bytes, source_format="epidoc")
                if len(parsed) < min_lines:
                    continue
            except Exception:
                continue

        rel_path = str(xml_path.relative_to(repo)).replace("\\", "/")
        ms_id = f"TM{tm_id}" if tm_id is not None else re.sub(r"[^A-Za-z0-9]", "", xml_path.stem)
        results.append(
            {
                "manuscript_id": ms_id,
                "title": title or xml_path.stem,
                "tm_id": tm_id,
                "date_range": (yr_min, yr_max),
                "idp_rel_path": rel_path,
                "image_urls": image_urls,
            }
        )
        if limit > 0 and len(results) >= limit:
            break

    results.sort(key=lambda item: (item["idp_rel_path"], item["manuscript_id"]))
    return results


# ---------------------------------------------------------------------------
# Pretrained model downloader (Zenodo + MD5 + HuggingFace Hub fallback)
# ---------------------------------------------------------------------------


def _stream_download_with_md5(
    sess,
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    timeout: float = 120.0,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = _http_get(sess, url, timeout=timeout, stream=True)
    _check_status(resp, url)

    hasher = hashlib.md5()
    tmp_path = dest.with_name(dest.name + ".tmp")
    try:
        with tmp_path.open("wb") as fh:
            if hasattr(resp, "iter_content"):
                for chunk in resp.iter_content(chunk_size=131072):
                    if chunk:
                        fh.write(chunk)
                        hasher.update(chunk)
            else:
                data = _resp_bytes(resp)
                fh.write(data)
                hasher.update(data)

        if tmp_path.stat().st_size == 0:
            raise ValueError(f"Downloaded empty model artifact from {url}")

        if expected_md5:
            actual_md5 = hasher.hexdigest().lower()
            want_md5 = expected_md5.lower().removeprefix("md5:")
            if actual_md5 != want_md5:
                raise ValueError(f"MD5 mismatch for {dest.name}: got {actual_md5}, expected {want_md5}")

        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


def download_zenodo_model(
    record_id: int | str,
    out_dir: str | Path,
    *,
    filename_regex: str = r"\.(safetensors|mlmodel)$",
    hf_repo: str | None = None,
    hf_fallback_url: str | None = None,
    session=None,
    overwrite: bool = False,
) -> Path:
    """Download a Kraken pretrained checkpoint from Zenodo with MD5 check and HF fallback."""
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    sess = session or _create_http_session()
    name_pat = re.compile(filename_regex, re.IGNORECASE)

    zenodo_err: Exception | None = None
    try:
        api_url = f"https://zenodo.org/api/records/{record_id}"
        resp = _http_get(sess, api_url)
        _check_status(resp, api_url)
        record = _resp_json(resp)
        files = record.get("files") or []

        matching = [
            f for f in files if isinstance(f, dict) and name_pat.search(str(f.get("key") or f.get("filename") or ""))
        ]
        if not matching:
            raise RuntimeError(f"No files matching {filename_regex!r} in Zenodo record {record_id}")

        target = matching[0]
        fname = str(target.get("key") or target.get("filename"))
        dl_url = (
            (target.get("links") or {}).get("self")
            or f"https://zenodo.org/records/{record_id}/files/{fname}?download=1"
        )
        checksum = target.get("checksum")
        dest_path = dest_dir / fname

        if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
            return dest_path

        return _stream_download_with_md5(sess, dl_url, dest_path, expected_md5=checksum)
    except Exception as exc:
        zenodo_err = exc

    # HuggingFace mirror fallback
    hf_candidates: list[tuple[str, str]] = []
    if hf_repo:
        try:
            tree_url = f"https://huggingface.co/api/models/{hf_repo}/tree/main"
            tree_resp = _http_get(sess, tree_url)
            _check_status(tree_resp, tree_url)
            entries = _resp_json(tree_resp)
            if isinstance(entries, list):
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    rpath = str(item.get("path", ""))
                    if rpath and name_pat.search(rpath):
                        fname = Path(rpath).name
                        hf_candidates.append(
                            (fname, f"https://huggingface.co/{hf_repo}/resolve/main/{rpath}")
                        )
        except Exception:
            pass

    if hf_fallback_url:
        fname = Path(hf_fallback_url.split("?")[0]).name or "pretrained_model.safetensors"
        hf_candidates.append((fname, hf_fallback_url))

    for fname, dl_url in hf_candidates:
        dest_path = dest_dir / fname
        if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
            return dest_path
        try:
            return _stream_download_with_md5(sess, dl_url, dest_path)
        except Exception:
            continue

    raise RuntimeError(
        f"Failed downloading pretrained model from Zenodo record {record_id} ({zenodo_err}) and HF fallback"
    )


# ---------------------------------------------------------------------------
# Stage A / Stage B orchestrators & dataset audit
# ---------------------------------------------------------------------------


def download_stage_a(
    root_dir: str | Path,
    *,
    catalog: dict[str, Any] | None = None,
    manuscript_ids: Sequence[str] | None = None,
    include_pretrained: bool = True,
    max_width: int | None = None,
    jpeg_quality: int | None = None,
    delay_sec: float | None = None,
    session=None,
    overwrite: bool = False,
) -> list[ManuscriptDownloadReport]:
    """Download enabled Stage A majuscules (+ default PP-OCRv6 base model) under ``root_dir``."""
    root = Path(root_dir)
    cat = catalog or load_dataset_catalog()
    defaults = cat.get("defaults", {})
    w = int(max_width if max_width is not None else defaults.get("target_max_width_px", 2400))
    q = int(jpeg_quality if jpeg_quality is not None else defaults.get("jpeg_quality", 92))
    d = float(delay_sec if delay_sec is not None else defaults.get("request_delay_sec", 1.0))

    sess = session or _create_http_session()
    reports: list[ManuscriptDownloadReport] = []

    if include_pretrained:
        pretrained_dir = root / "pretrained"
        for model_key, minfo in (cat.get("pretrained_models") or {}).items():
            if not minfo.get("enabled_by_default", False):
                continue
            try:
                out_model = download_zenodo_model(
                    minfo["zenodo_record_id"],
                    pretrained_dir,
                    filename_regex=minfo.get("filename_regex", r"\.(safetensors|mlmodel)$"),
                    hf_repo=minfo.get("hf_repo"),
                    hf_fallback_url=minfo.get("hf_fallback_url"),
                    session=sess,
                    overwrite=overwrite,
                )
                reports.append(
                    ManuscriptDownloadReport(
                        manuscript_id=model_key,
                        stage="pretrained",
                        source=f"Zenodo:{minfo['zenodo_record_id']}",
                        notes=[f"Saved {out_model.name}"],
                    )
                )
            except Exception as exc:
                reports.append(
                    ManuscriptDownloadReport(
                        manuscript_id=model_key,
                        stage="pretrained",
                        source=f"Zenodo:{minfo.get('zenodo_record_id')}",
                        errors=[str(exc)],
                    )
                )

    id_filter = {str(x) for x in manuscript_ids} if manuscript_ids is not None else None
    img_dir = root / "data" / "stage_a_tei" / "images"
    xml_dir = root / "data" / "stage_a_tei" / "xml"

    for entry in cat.get("stage_a_majuscules") or []:
        if not entry.get("enabled", True):
            continue
        ms_id = str(entry["manuscript_id"])
        if id_filter is not None and ms_id not in id_filter:
            continue
        rep = download_ntvmr_manuscript(
            entry,
            img_dir,
            xml_dir,
            stage="stage_a",
            max_width=w,
            jpeg_quality=q,
            delay_sec=d,
            session=sess,
            overwrite=overwrite,
        )
        reports.append(rep)

    return reports


def download_stage_b(
    root_dir: str | Path,
    *,
    catalog: dict[str, Any] | None = None,
    manuscript_ids: Sequence[str] | None = None,
    include_codices: bool = True,
    include_oxyrhynchus: bool = True,
    include_dclp: bool = True,
    max_width: int | None = None,
    jpeg_quality: int | None = None,
    delay_sec: float | None = None,
    session=None,
    overwrite: bool = False,
) -> list[ManuscriptDownloadReport]:
    """Download enabled Stage B early Christian papyri datasets under ``root_dir``."""
    root = Path(root_dir)
    cat = catalog or load_dataset_catalog()
    defaults = cat.get("defaults", {})
    w = int(max_width if max_width is not None else defaults.get("target_max_width_px", 2400))
    q = int(jpeg_quality if jpeg_quality is not None else defaults.get("jpeg_quality", 92))
    d = float(delay_sec if delay_sec is not None else defaults.get("request_delay_sec", 1.0))

    sess = session or _create_http_session()
    id_filter = {str(x) for x in manuscript_ids} if manuscript_ids is not None else None

    img_dir = root / "data" / "stage_b_papyri" / "images"
    xml_dir = root / "data" / "stage_b_papyri" / "tei_xml"
    stage_b_cat = cat.get("stage_b_papyri") or {}

    reports: list[ManuscriptDownloadReport] = []

    if include_codices:
        for entry in stage_b_cat.get("major_codices") or []:
            if not entry.get("enabled", True):
                continue
            ms_id = str(entry["manuscript_id"])
            if id_filter is not None and ms_id not in id_filter:
                continue
            reports.append(
                download_ntvmr_manuscript(
                    entry,
                    img_dir,
                    xml_dir,
                    stage="stage_b",
                    max_width=w,
                    jpeg_quality=q,
                    delay_sec=d,
                    session=sess,
                    overwrite=overwrite,
                )
            )

    if include_oxyrhynchus:
        for entry in stage_b_cat.get("oxyrhynchus_nt_fragments") or []:
            if not entry.get("enabled", True):
                continue
            ms_id = str(entry["manuscript_id"])
            if id_filter is not None and ms_id not in id_filter:
                continue
            reports.append(
                download_ntvmr_manuscript(
                    entry,
                    img_dir,
                    xml_dir,
                    stage="stage_b",
                    max_width=w,
                    jpeg_quality=q,
                    delay_sec=d,
                    session=sess,
                    overwrite=overwrite,
                )
            )

    if include_dclp:
        for entry in stage_b_cat.get("dclp_christian_papyri") or []:
            if not entry.get("enabled", True):
                continue
            ms_id = str(entry["manuscript_id"])
            if id_filter is not None and ms_id not in id_filter:
                continue
            reports.append(
                download_dclp_entry(
                    entry,
                    img_dir,
                    xml_dir,
                    stage="stage_b",
                    max_width=w,
                    jpeg_quality=q,
                    delay_sec=min(d, 0.5),
                    session=sess,
                    overwrite=overwrite,
                )
            )

    return reports


def _collect_image_xml_stems(images_dir: Path, xml_dir: Path) -> tuple[set[str], set[str]]:
    img_stems = {
        p.stem
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    } if images_dir.exists() else set()
    xml_stems = {
        p.stem for p in xml_dir.glob("*.xml") if p.is_file()
    } if xml_dir.exists() else set()
    return img_stems, xml_stems


def audit_dataset_directory(
    root_dir: str | Path,
    *,
    catalog: dict[str, Any] | None = None,
    config: NormalizationConfig | None = None,
    sample_xml_limit: int = 20,
) -> DatasetAuditReport:
    """Inspect Stage A, Stage B, and pretrained assets and audit NFD alphabet compliance."""
    root = Path(root_dir)
    cat = catalog or load_dataset_catalog()
    defaults = cat.get("defaults", {})
    cfg = config or NormalizationConfig(
        use_lunate_sigma=bool(defaults.get("use_lunate_sigma", False))
    )

    manuscript_counts: dict[str, dict[str, int]] = {}

    def _bump(ms_id: str, key: str, delta: int = 1) -> None:
        bucket = manuscript_counts.setdefault(
            ms_id,
            {
                "stage_a_raw": 0,
                "stage_a_tei_paired": 0,
                "stage_b_images": 0,
                "stage_b_xmls": 0,
                "stage_b_paired": 0,
            },
        )
        bucket[key] = bucket.get(key, 0) + delta

    # Stage A raw (PAGE / ALTO XML paired in data/stage_a_raw)
    stage_a_raw_dir = root / "data" / "stage_a_raw"
    a_raw_imgs, a_raw_xmls = _collect_image_xml_stems(stage_a_raw_dir, stage_a_raw_dir)
    a_raw_paired = sorted(a_raw_imgs & a_raw_xmls)
    for stem in a_raw_paired:
        _bump(stem.split("_")[0], "stage_a_raw")

    # Stage A TEI (images/ + xml/)
    a_tei_imgs, a_tei_xmls = _collect_image_xml_stems(
        root / "data" / "stage_a_tei" / "images",
        root / "data" / "stage_a_tei" / "xml",
    )
    a_tei_paired = sorted(a_tei_imgs & a_tei_xmls)
    for stem in a_tei_paired:
        _bump(stem.split("_")[0], "stage_a_tei_paired")

    # Stage B (stage_b_papyri/images + stage_b_papyri/tei_xml)
    b_img_dir = root / "data" / "stage_b_papyri" / "images"
    b_xml_dir = root / "data" / "stage_b_papyri" / "tei_xml"
    b_imgs, b_xmls = _collect_image_xml_stems(b_img_dir, b_xml_dir)
    b_paired = sorted(b_imgs & b_xmls)
    for stem in b_imgs:
        _bump(stem.split("_")[0], "stage_b_images")
    for stem in b_xmls:
        _bump(stem.split("_")[0], "stage_b_xmls")
    for stem in b_paired:
        _bump(stem.split("_")[0], "stage_b_paired")

    # Pretrained weights
    pretrained_dir = root / "pretrained"
    pretrained_models: list[str] = []
    if pretrained_dir.exists():
        pretrained_models = sorted(
            p.name
            for p in pretrained_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".safetensors", ".mlmodel")
        )

    # Sampled NFD alphabet audit across available XML files
    alphabet_warnings: list[str] = []
    sampled_xml_paths: list[tuple[Path, str]] = []
    for stem in a_tei_paired[: max(1, sample_xml_limit // 2)]:
        sampled_xml_paths.append((root / "data" / "stage_a_tei" / "xml" / f"{stem}.xml", "tei"))
    for stem in b_paired[: max(1, sample_xml_limit - len(sampled_xml_paths))]:
        sampled_xml_paths.append((b_xml_dir / f"{stem}.xml", "tei"))
    for stem in a_raw_paired[: max(0, sample_xml_limit - len(sampled_xml_paths))]:
        sampled_xml_paths.append((stage_a_raw_dir / f"{stem}.xml", "htr"))

    for xml_path, kind in sampled_xml_paths:
        try:
            if kind == "tei":
                lines = parse_tei_diplomatic_xml(
                    xml_path,
                    config=cfg,
                    manuscript_id=xml_path.stem.split("_")[0],
                    source_format="auto",
                )
                texts = [ln.normalized_text for ln in lines]
            else:
                txt = xml_path.read_text(encoding="utf-8", errors="ignore")
                doc = read_altoxml(xml_path) if "<alto" in txt.lower() else read_pagexml(xml_path)
                texts = [
                    normalize_leiden_diplomatic(ln.text, config=cfg, is_plain_leiden=True)
                    for ln in doc.lines
                    if ln.text.strip()
                ]
            bad = validate_alphabet(texts, config=cfg)
            if bad:
                chars_preview = ", ".join(f"{repr(k)}:{v}" for k, v in sorted(bad.items())[:5])
                alphabet_warnings.append(f"{xml_path.name}: unexpected codepoints {chars_preview}")
        except Exception as exc:
            alphabet_warnings.append(f"{xml_path.name}: failed parse ({exc})")

    return DatasetAuditReport(
        root_dir=str(root),
        stage_a_raw_pairs=len(a_raw_paired),
        stage_a_tei_images=len(a_tei_imgs),
        stage_a_tei_xmls=len(a_tei_xmls),
        stage_a_tei_paired=len(a_tei_paired),
        stage_b_images=len(b_imgs),
        stage_b_xmls=len(b_xmls),
        stage_b_paired=len(b_paired),
        stage_b_unpaired_images=len(b_imgs - b_xmls),
        stage_b_unpaired_xmls=len(b_xmls - b_imgs),
        pretrained_models=pretrained_models,
        manuscript_counts=manuscript_counts,
        alphabet_warnings=alphabet_warnings,
        ready_for_stage_a=(len(a_raw_paired) + len(a_tei_paired)) > 0,
        ready_for_stage_b=len(b_paired) > 0,
    )
