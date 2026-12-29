"""Offline unit tests for Stage A/B downloading, TEI splitting, batch alignment, and Kraken v7 utils."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import struct

from PIL import Image
import pytest

from papyri_htr.alignment import (
    align_lines_to_transcription,
    batch_align_directory,
    filter_aligned_lines,
)
from papyri_htr.download import (
    audit_dataset_directory,
    discover_dclp_christian_papyri,
    download_and_resize_image,
    download_dclp_entry,
    download_ntvmr_manuscript,
    download_stage_a,
    download_stage_b,
    download_zenodo_model,
    load_dataset_catalog,
    match_folio_to_canvas,
    normalize_folio_key,
    parse_iiif_manifest,
    select_evenly_spaced,
)
from papyri_htr.kraken_utils import (
    build_ketos_train_command,
    build_ketos_train_command_auto,
    find_latest_checkpoint,
    inspect_mlmodel,
)
from papyri_htr.normalization import NormalizationConfig
from papyri_htr.xml_parsers import (
    PageDocument,
    PageLine,
    TranscriptionLine,
    detect_tei_format,
    normalize_htr_xml_file,
    parse_tei_diplomatic_xml,
    read_altoxml,
    read_pagexml,
    sanitize_folio_id,
    split_tei_by_page,
    split_tei_xml_to_folio_files,
    write_altoxml,
    write_pagexml,
)


# ---------------------------------------------------------------------------
# Offline mock HTTP transport helpers
# ---------------------------------------------------------------------------


def _make_jpeg_bytes(width: int = 800, height: int = 600, mode: str = "RGB") -> bytes:
    im = Image.new(mode, (width, height), color=(215, 198, 170) if mode == "RGB" else (215, 198, 170, 255))
    buf = io.BytesIO()
    if mode in ("RGBA", "LA", "PA"):
        im.save(buf, format="PNG")
    else:
        im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int = 200, body: bytes | str | dict | list = b""):
        self.status_code = status_code
        if isinstance(body, (dict, list)):
            self._bytes = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            self._bytes = body.encode("utf-8")
        else:
            self._bytes = body
        self.content = self._bytes
        self.headers = {}

    @property
    def text(self) -> str:
        return self._bytes.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self._bytes), chunk_size):
            yield self._bytes[i : i + chunk_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockSession:
    def __init__(self, routes: dict[str, _FakeResponse]):
        self.routes = routes
        self.calls: list[str] = []

    def get(self, url: str, **kwargs):
        self.calls.append(url)
        if url in self.routes:
            return self.routes[url]
        return _FakeResponse(status_code=404, body=f"Not found: {url}")


# ---------------------------------------------------------------------------
# Catalog integrity tests
# ---------------------------------------------------------------------------


def test_dataset_catalog_schema_and_naming_invariants():
    cat = load_dataset_catalog()
    assert cat["defaults"]["target_max_width_px"] == 2400
    assert cat["defaults"]["use_lunate_sigma"] is False
    assert "ppocrv6_small" in cat["pretrained_models"]

    seen_ids: set[str] = set()
    stage_b_ids: set[str] = set()

    for entry in cat["stage_a_majuscules"]:
        ms_id = entry["manuscript_id"]
        assert "_" not in ms_id, f"Underscore forbidden in manuscript_id: {ms_id}"
        assert ms_id not in seen_ids
        seen_ids.add(ms_id)

    stage_b = cat["stage_b_papyri"]
    for group in ("major_codices", "oxyrhynchus_nt_fragments", "dclp_christian_papyri"):
        for entry in stage_b[group]:
            ms_id = entry["manuscript_id"]
            assert "_" not in ms_id, f"Underscore forbidden in manuscript_id: {ms_id}"
            assert ms_id not in seen_ids
            seen_ids.add(ms_id)
            stage_b_ids.add(ms_id)

    for pinned in stage_b["pinned_test_unseen_hands"]:
        assert pinned in stage_b_ids

    serialized = json.dumps(cat).lower()
    assert "csntm.org" not in serialized


# ---------------------------------------------------------------------------
# XML parser, TEI page splitter, ALTO/PAGE normalization tests
# ---------------------------------------------------------------------------


def test_tei_format_detection_splitting_and_malformed_xml_recovery(tmp_path: Path):
    assert sanitize_folio_id("f. 001v (Mt 1)") == "f001v-Mt1"
    assert "_" not in sanitize_folio_id("fol_12_verso")

    bezae_xml = """<TEI xmlns="http://www.tei-c.org/ns/1.0">
    <text><body>
      <pb n="1r"/>
      <cb n="1"/>
      <lb n="1"/><w>εν</w> <w>αρχη</w> &nbsp; &badent
      <lb n="2"/><w>ην</w> <w>ο</w> <w>λογος</w>\x07
      <pb n="1v"/>
      <cb n="1"/>
      <lb n="1"/><w>και</w> <w>θεος</w>
    </body></text></TEI>TRAILING_JUNK"""

    assert detect_tei_format(bezae_xml.encode("utf-8")) == "intf"
    pages = split_tei_by_page(bezae_xml.encode("utf-8"), manuscript_id="GA05", source_format="intf")
    assert list(pages.keys()) == ["1r", "1v"]
    assert pages["1r"][0].normalized_text == "ΕΝΑΡΧΗ"
    assert pages["1r"][1].normalized_text == "ΗΝΟΛΟΓΟΣ"
    assert pages["1v"][0].normalized_text == "ΚΑΙΘΕΟΣ"

    out_dir = tmp_path / "split_xml"
    written = split_tei_xml_to_folio_files(
        bezae_xml.encode("utf-8"),
        out_dir,
        manuscript_id="GA05",
        source_format="intf",
    )
    assert set(written.keys()) == {"1r", "1v"}
    assert written["1r"].name == "GA05_1r.xml"
    assert written["1v"].name == "GA05_1v.xml"

    reparsed_1v = parse_tei_diplomatic_xml(written["1v"], manuscript_id="GA05", source_format="auto")
    assert [ln.normalized_text for ln in reparsed_1v] == ["ΚΑΙΘΕΟΣ"]


def test_altoxml_roundtrip_and_normalize_htr_xml_file(tmp_path: Path):
    doc = PageDocument(
        image_filename="GA05_1v.jpg",
        image_width=1200,
        image_height=1600,
        lines=[
            PageLine("l001", [(10, 50), (300, 50)], [(10, 30), (300, 30), (300, 70), (10, 70)], "[εν αρχ]η θ(εο)ς"),
            PageLine("l002", [(10, 120), (300, 120)], [(10, 100), (300, 100), (300, 140), (10, 140)], "   "),
        ],
    )
    raw_alto = tmp_path / "raw.alto.xml"
    raw_page = tmp_path / "raw.page.xml"
    write_altoxml(doc, raw_alto)
    write_pagexml(doc, raw_page)

    parsed_alto = read_altoxml(raw_alto)
    assert parsed_alto.image_filename == "GA05_1v.jpg"
    assert parsed_alto.image_width == 1200 and parsed_alto.image_height == 1600
    assert parsed_alto.lines[0].text == "[εν αρχ]η θ(εο)ς"

    norm_alto_path = tmp_path / "norm.alto.xml"
    norm_page_path = tmp_path / "norm.page.xml"
    norm_alto_doc, dropped_a = normalize_htr_xml_file(raw_alto, norm_alto_path)
    norm_page_doc, dropped_p = normalize_htr_xml_file(raw_page, norm_page_path)

    assert dropped_a == 1 and dropped_p == 1
    assert len(norm_alto_doc.lines) == 1 and len(norm_page_doc.lines) == 1
    assert norm_alto_doc.lines[0].text == "…ΗΘΣ"
    assert norm_page_doc.lines[0].text == "…ΗΘΣ"


# ---------------------------------------------------------------------------
# Column-aware alignment & batch alignment tests
# ---------------------------------------------------------------------------


def test_multicolumn_vaticanus_alignment_and_filter_aligned_lines():
    # Three columns placed horizontally across x=100, x=500, x=900 with unequal counts (2, 1, 2)
    detected = [
        PageLine("l1", [(100, 100), (280, 100)], [], "ΕΝΑΡΧΗ"),
        PageLine("l2", [(100, 150), (280, 150)], [], "ΗΝΟΛΟΓΟΣ"),
        PageLine("l3", [(500, 100), (680, 100)], [], "ΚΑΙΘΕΟΣ"),
        PageLine("l4", [(900, 100), (1080, 100)], [], "ΗΝΟΛΟΓΟΣ"),
        PageLine("l5", [(900, 150), (1080, 150)], [], "ΟΥΤΟΣ"),
    ]
    xml_lines = [
        TranscriptionLine("1", "εν αρχη", "ΕΝΑΡΧΗ", column_id="1"),
        TranscriptionLine("2", "ην ο λογος", "ΗΝΟΛΟΓΟΣ", column_id="1"),
        TranscriptionLine("1", "και θεος", "ΚΑΙΘΕΟΣ", column_id="2"),
        TranscriptionLine("1", "ην ο λογος", "ΗΝΟΛΟΓΟΣ", column_id="3"),
        TranscriptionLine("2", "ουτος", "ΟΥΤΟΣ", column_id="3"),
    ]

    aligned, report = align_lines_to_transcription(detected, xml_lines, column_aware=True)
    assert report.method.startswith("column_")
    assert [ln.text for ln in aligned] == ["ΕΝΑΡΧΗ", "ΗΝΟΛΟΓΟΣ", "ΚΑΙΘΕΟΣ", "ΗΝΟΛΟΓΟΣ", "ΟΥΤΟΣ"]

    aligned[1].needs_review = True
    aligned[1].alignment_score = 0.40
    kept = filter_aligned_lines(aligned, min_similarity=0.65, drop_flagged=True)
    assert len(kept) == 4
    assert all(not ln.needs_review for ln in kept)


def test_batch_align_directory_stage_a_and_stage_b_modes(tmp_path: Path):
    img_dir = tmp_path / "images"
    xml_dir = tmp_path / "xml"
    img_dir.mkdir()
    xml_dir.mkdir()

    # Create 2 paired folios + 1 corrupt XML
    for stem in ("P66_1r", "P66_1v", "P66_bad"):
        Image.new("RGB", (600, 400), color=(220, 210, 180)).save(img_dir / f"{stem}.jpg")

    (xml_dir / "P66_1r.xml").write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
        '<pb n="1r"/><lb n="1"/>ΕΝΑΡΧΗ<lb n="2"/>ΗΝΟΛΟΓΟΣ</body></text></TEI>',
        encoding="utf-8",
    )
    (xml_dir / "P66_1v.xml").write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
        '<pb n="1v"/><lb n="1"/>ΚΑΙΘΕΟΣ<lb n="2"/>ΟΥΤΟΣ</body></text></TEI>',
        encoding="utf-8",
    )
    # Invalid / empty XML with no root element to trigger exception in error isolation test
    (xml_dir / "P66_bad.xml").write_text("", encoding="utf-8")

    def fake_segment(im: Image.Image) -> list[PageLine]:
        # Make P66_1r match cleanly, and P66_1v mismatch badly if OCR text used, or mismatch line count
        return [
            PageLine("l001", [(50, 80), (400, 80)], [(50, 60), (400, 60), (400, 100), (50, 100)], "ΕΝΑΡΧΗ"),
            PageLine("l002", [(50, 160), (400, 160)], [(50, 140), (400, 140), (400, 180), (50, 180)], "ΖΖΖΖΖΖ"),
        ]

    # Stage A hands-free filter: drops low-similarity lines
    out_a = tmp_path / "stage_a_out"
    entries_a = batch_align_directory(
        img_dir,
        xml_dir,
        out_a,
        review_similarity_threshold=0.65,
        min_similarity_keep=0.65,
        drop_flagged=True,
        min_kept_lines=1,
        segment_fn=fake_segment,
    )
    by_id_a = {e.folio_id: e for e in entries_a}
    assert by_id_a["P66_1r"].status == "aligned"
    assert by_id_a["P66_1r"].kept_count == 1  # second line had similarity 0.0 -> filtered out!
    assert by_id_a["P66_1v"].status == "dropped_low_lines"
    assert by_id_a["P66_bad"].status == "error"

    # Stage B batch mode with ALTO export + review_queue.json + skip_existing
    out_b_page = tmp_path / "stage_b_page"
    out_b_alto = tmp_path / "stage_b_alto"
    entries_b = batch_align_directory(
        img_dir,
        xml_dir,
        out_b_page,
        out_b_alto,
        review_similarity_threshold=0.65,
        drop_flagged=False,
        segment_fn=fake_segment,
    )
    queue_file = out_b_page / "review_queue.json"
    assert queue_file.exists()
    q_data = json.loads(queue_file.read_text(encoding="utf-8"))
    folios_q = q_data["folios"]
    assert q_data["total_folios"] == len(folios_q) == 3
    assert folios_q[0]["flagged_for_review"] >= folios_q[-1]["flagged_for_review"]
    assert (out_b_alto / "P66_1r.xml").exists()
    assert len(read_pagexml(out_b_page / "P66_1r.xml").lines) == 2

    # Second run skips existing aligned folios
    entries_b2 = batch_align_directory(
        img_dir,
        xml_dir,
        out_b_page,
        out_b_alto,
        skip_existing=True,
        segment_fn=fake_segment,
    )
    by_id_b2 = {e.folio_id: e for e in entries_b2}
    assert by_id_b2["P66_1r"].status == "skipped_existing"


# ---------------------------------------------------------------------------
# IIIF, Image Resizing, NTVMR, Figshare, Zenodo, DCLP Discovery & Audit
# ---------------------------------------------------------------------------


def test_iiif_v2_v3_parsing_folio_matching_and_evenly_spaced():
    assert select_evenly_spaced(list(range(10)), 4) == [0, 3, 6, 9]

    v2_manifest = {
        "sequences": [
            {
                "canvases": [
                    {
                        "label": "f. 001r",
                        "width": 3000,
                        "height": 4000,
                        "images": [
                            {
                                "resource": {
                                    "@id": "https://iiif.example.org/1r/full/max/0/default.jpg",
                                    "service": {"@id": "https://iiif.example.org/1r"},
                                }
                            }
                        ],
                    },
                    {
                        "label": "fol. 001v (Matthew 1)",
                        "width": 3000,
                        "height": 4000,
                        "images": [
                            {
                                "resource": {
                                    "@id": "https://iiif.example.org/1v/full/max/0/default.jpg",
                                    "service": {"@id": "https://iiif.example.org/1v"},
                                }
                            }
                        ],
                    },
                    {
                        "label": "fol. 011v",
                        "images": [{"resource": {"@id": "https://iiif.example.org/11v.jpg"}}],
                    },
                ]
            }
        ]
    }
    canvases_v2 = parse_iiif_manifest(v2_manifest)
    assert len(canvases_v2) == 3
    assert canvases_v2[0].image_url == "https://iiif.example.org/1r/full/2400,/0/default.jpg"
    assert normalize_folio_key("fol. 001v (Matthew 1)") == "1v"
    assert match_folio_to_canvas("1v", canvases_v2).index == 1
    assert match_folio_to_canvas("1v", canvases_v2).label != "fol. 011v"

    v3_manifest = {
        "items": [
            {
                "label": {"en": ["2 verso"]},
                "items": [
                    {
                        "items": [
                            {
                                "body": {
                                    "id": "https://iiif.example.org/v3/2v.jpg",
                                    "service": [{"id": "https://iiif.example.org/v3/2v"}],
                                }
                            }
                        ]
                    }
                ],
            }
        ]
    }
    canvases_v3 = parse_iiif_manifest(v3_manifest)
    assert len(canvases_v3) == 1
    assert normalize_folio_key("2 verso") == "2v"
    assert match_folio_to_canvas("f. 2v", canvases_v3) is not None


def test_download_and_resize_image_downscales_atomic_and_skips_csntm(tmp_path: Path):
    big_png = _make_jpeg_bytes(4000, 2000, mode="RGBA")
    sess = _MockSession({"https://img.example.org/folio.png": _FakeResponse(200, big_png)})

    out_jpg = tmp_path / "GA05_1v.jpg"
    dest, downloaded = download_and_resize_image(
        "https://img.example.org/folio.png",
        out_jpg,
        max_width=2400,
        session=sess,
    )
    assert downloaded is True and dest.exists()
    assert not list(tmp_path.glob("*.tmp"))

    with Image.open(out_jpg) as saved:
        assert saved.mode == "RGB"
        assert saved.width == 2400
        assert saved.height == 1200

    # Idempotent skip on second call
    _, downloaded2 = download_and_resize_image(
        "https://img.example.org/folio.png",
        out_jpg,
        session=sess,
    )
    assert downloaded2 is False
    assert len(sess.calls) == 1

    with pytest.raises(ValueError):
        download_and_resize_image("https://images.csntm.org/secret.jpg", tmp_path / "bad.jpg", session=sess)


def test_mocked_download_ntvmr_bezae_github_and_ntvmr_orphan_cleanup(tmp_path: Path):
    bezae_tei = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
      <pb n="1r"/><lb n="1"/>ΕΝΑΡΧΗ
      <pb n="1v"/><lb n="1"/>ΚΑΤΑΜΑΘΘΑΙΟΝ
      <pb n="2r"/><lb n="1"/>ΒΙΒΛΟΣ
      <pb n="2v"/><lb n="1"/>ΓΕΝΕΣΕΩΣ
    </body></text></TEI>"""

    bezae_manifest = {
        "sequences": [
            {
                "canvases": [
                    {"label": "f. 1r", "images": [{"resource": {"@id": "https://img/bezae_1r.jpg"}}]},
                    {"label": "f. 1v", "images": [{"resource": {"@id": "https://img/bezae_1v.jpg"}}]},
                    {"label": "f. 2v", "images": [{"resource": {"@id": "https://img/bezae_2v.jpg"}}]},
                ]
            }
        ]
    }

    ntvmr_meta = {
        "manuscripts": {
            "manuscript": {
                "pages": {
                    "page": [
                        {"pageID": "10", "folio": "1r", "image": {"uri": "https://images.csntm.org/skip_me.jpg"}},
                        {"pageID": "11", "folio": "1v", "image": {"uri": "https://ntvmr.example.org/p66_1v.jpg"}},
                        {"pageID": "12", "folio": "2r", "image": {"uri": "https://ntvmr.example.org/p66_2r.jpg"}},
                    ]
                }
            }
        }
    }

    img_bytes = _make_jpeg_bytes(800, 600)
    routes = {
        "https://example.org/bezae.xml": _FakeResponse(200, bezae_tei),
        "https://example.org/bezae_iiif": _FakeResponse(200, bezae_manifest),
        "https://img/bezae_1v.jpg": _FakeResponse(200, img_bytes),
        "https://img/bezae_2v.jpg": _FakeResponse(200, img_bytes),
        "https://ntvmr.uni-muenster.de/community/vmr/api/metadata/manuscript/get/?docID=10066&format=json": _FakeResponse(200, ntvmr_meta),
        "https://ntvmr.uni-muenster.de/community/vmr/api/transcript/get/?docID=10066&pageID=11&format=teiraw": _FakeResponse(200, '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><pb n="1v"/></body></text></TEI>'),
        "https://ntvmr.uni-muenster.de/community/vmr/api/transcript/get/?docID=10066&pageID=12&format=teiraw": _FakeResponse(200, '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><pb n="2r"/><lb n="1"/>ΕΝΑΡΧΗ</body></text></TEI>'),
        "https://ntvmr.example.org/p66_2r.jpg": _FakeResponse(200, img_bytes),
    }
    sess = _MockSession(routes)

    a_img = tmp_path / "a_img"
    a_xml = tmp_path / "a_xml"
    a_xml.mkdir(parents=True)
    # Pre-create orphan XML that has no matching image
    (a_xml / "GA05_orphan.xml").write_text("<TEI/>", encoding="utf-8")

    rep_a = download_ntvmr_manuscript(
        {
            "manuscript_id": "GA05",
            "iiif_manifest": "https://example.org/bezae_iiif",
            "tei_github_raw": "https://example.org/bezae.xml",
            "page_filter": "verso_only",
            "max_folios": 2,
        },
        a_img,
        a_xml,
        stage="stage_a",
        delay_sec=0.0,
        session=sess,
    )
    assert rep_a.paired_folios == 2
    assert (a_img / "GA05_1v.jpg").exists() and (a_xml / "GA05_1v.xml").exists()
    assert (a_img / "GA05_2v.jpg").exists() and (a_xml / "GA05_2v.xml").exists()
    assert not (a_img / "GA05_1r.jpg").exists()
    assert not (a_xml / "GA05_orphan.xml").exists()

    # Path B NTVMR: skips CSNTM page 10, skips empty TEI page 11, downloads paired page 12
    b_img = tmp_path / "b_img"
    b_xml = tmp_path / "b_xml"
    rep_b = download_ntvmr_manuscript(
        {"manuscript_id": "P66", "ntvmr_doc_id": 10066, "max_folios": 2},
        b_img,
        b_xml,
        stage="stage_b",
        delay_sec=0.0,
        session=sess,
    )
    assert rep_b.paired_folios == 1
    assert (b_img / "P66_2r.jpg").exists() and (b_xml / "P66_2r.xml").exists()
    assert not (b_img / "P66_1v.jpg").exists()
    assert not (b_img / "P66_1r.jpg").exists()


def test_mocked_figshare_zenodo_hf_dclp_discovery_and_audit(tmp_path: Path):
    img_bytes = _make_jpeg_bytes(600, 400)
    model_bytes = b"dummy-ppocrv6-weights"
    model_md5 = hashlib.md5(model_bytes).hexdigest()

    fig_json = {
        "files": [
            {"name": "README.pdf", "mimetype": "application/pdf", "download_url": "https://fig/readme.pdf"},
            {"name": "POxy3528_recto.tif", "mimetype": "image/tiff", "download_url": "https://fig/3528.tif"},
        ]
    }
    epidoc_xml = '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div type="edition"><lb n="1"/>ΠΙΣΤΙΣ</div></body></text></TEI>'

    zenodo_ok = {
        "files": [
            {
                "key": "ppocrv6_small.safetensors",
                "checksum": f"md5:{model_md5}",
                "links": {"self": "https://zenodo.org/files/ppocr.safetensors"},
            }
        ]
    }

    routes = {
        "https://api.figshare.com/v2/articles/21173971": _FakeResponse(200, fig_json),
        "https://fig/3528.tif": _FakeResponse(200, img_bytes),
        "https://raw.githubusercontent.com/papyri/idp.data/master/DCLP/60/60187.xml": _FakeResponse(200, epidoc_xml),
        "https://zenodo.org/api/records/21788405": _FakeResponse(200, zenodo_ok),
        "https://zenodo.org/files/ppocr.safetensors": _FakeResponse(200, model_bytes),
        # Failing Zenodo falls back cleanly to HuggingFace
        "https://zenodo.org/api/records/99999": _FakeResponse(500, "Server Error"),
        "https://huggingface.co/api/models/org/repo/tree/main": _FakeResponse(
            200, [{"path": "fallback_ppocrv6.safetensors"}]
        ),
        "https://huggingface.co/org/repo/resolve/main/fallback_ppocrv6.safetensors": _FakeResponse(200, model_bytes),
    }
    sess = _MockSession(routes)

    # Catalog-driven Stage A/B download orchestrator test using subset
    custom_cat = {
        "defaults": {"target_max_width_px": 2400, "jpeg_quality": 92, "request_delay_sec": 0.0, "use_lunate_sigma": False},
        "pretrained_models": {
            "ppocrv6_small": {
                "zenodo_record_id": 21788405,
                "filename_regex": r"\.(safetensors|mlmodel)$",
                "enabled_by_default": True,
            }
        },
        "stage_a_majuscules": [],
        "stage_b_papyri": {
            "major_codices": [],
            "oxyrhynchus_nt_fragments": [],
            "dclp_christian_papyri": [
                {
                    "manuscript_id": "POxy3528",
                    "figshare_article_id": 21173971,
                    "idp_rel_path": "DCLP/60/60187.xml",
                    "enabled": True,
                }
            ],
        },
    }

    rep_a = download_stage_a(tmp_path, catalog=custom_cat, delay_sec=0.0, session=sess)
    assert any(r.stage == "pretrained" and not r.errors for r in rep_a)
    assert (tmp_path / "pretrained/ppocrv6_small.safetensors").exists()

    rep_b = download_stage_b(tmp_path, catalog=custom_cat, delay_sec=0.0, session=sess)
    assert len(rep_b) == 1 and rep_b[0].paired_folios == 1
    assert (tmp_path / "data/stage_b_papyri/images/POxy3528_r.jpg").exists()
    assert (tmp_path / "data/stage_b_papyri/tei_xml/POxy3528_r.xml").exists()

    # HF mirror fallback test
    fb_model = download_zenodo_model(
        99999,
        tmp_path / "pretrained_fb",
        hf_repo="org/repo",
        session=sess,
    )
    assert fb_model.name == "fallback_ppocrv6.safetensors" and fb_model.read_bytes() == model_bytes

    # Local DCLP discovery test
    idp_dir = tmp_path / "idp_repo"
    (idp_dir / "DCLP/60").mkdir(parents=True)
    (idp_dir / "DCLP/60/good_christian.xml").write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        '<teiHeader><fileDesc><titleStmt><title>Shepherd of Hermas Christian Codex</title></titleStmt>'
        '<publicationStmt><idno type="TM">60187</idno></publicationStmt></fileDesc>'
        '<profileDesc><creation><origDate notBefore="0200" notAfter="0300"/></creation></profileDesc>'
        '</teiHeader><text xml:lang="grc"><body><div type="edition"><lb n="1"/>ΘΣ</div></body></text></TEI>',
        encoding="utf-8",
    )
    (idp_dir / "DCLP/60/skip_homer.xml").write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        '<teiHeader><fileDesc><titleStmt><title>Homer Iliad Book 1</title></titleStmt></fileDesc>'
        '<profileDesc><creation><origDate notBefore="0200" notAfter="0300"/></creation></profileDesc>'
        '</teiHeader><text xml:lang="grc"><body><div type="edition"><lb n="1"/>ΜΗΝΙΝ</div></body></text></TEI>',
        encoding="utf-8",
    )
    (idp_dir / "DCLP/60/skip_late.xml").write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        '<teiHeader><fileDesc><titleStmt><title>Christian Homily</title></titleStmt></fileDesc>'
        '<profileDesc><creation><origDate notBefore="0700" notAfter="0800"/></creation></profileDesc>'
        '</teiHeader><text xml:lang="grc"><body><div type="edition"><lb n="1"/>ΘΣ</div></body></text></TEI>',
        encoding="utf-8",
    )
    (idp_dir / "DCLP/60/skip_stub.xml").write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        '<teiHeader><fileDesc><titleStmt><title>Christian Gospel Fragment</title></titleStmt>'
        '<publicationStmt><idno type="TM">99999</idno></publicationStmt></fileDesc>'
        '<profileDesc><creation><origDate notBefore="0200" notAfter="0300"/></creation></profileDesc>'
        '</teiHeader><text xml:lang="grc"><body><div type="edition"><ab></ab></div></body></text></TEI>',
        encoding="utf-8",
    )
    discovered = discover_dclp_christian_papyri(idp_dir, min_year=100, max_year=400, min_lines=1)
    assert len(discovered) == 1
    assert discovered[0]["tm_id"] == 60187
    assert discovered[0]["manuscript_id"] == "TM60187"

    # Dataset audit + Markdown table output
    audit = audit_dataset_directory(tmp_path, catalog=custom_cat)
    assert audit.stage_b_paired == 1
    assert audit.ready_for_stage_b is True
    assert "ppocrv6_small.safetensors" in audit.pretrained_models
    assert not audit.alphabet_warnings
    md = audit.to_markdown()
    assert "POxy3528" in md
    assert "Dataset Audit" in md


# ---------------------------------------------------------------------------
# Kraken 7 CLI, checkpoint resume, & safetensors inspection tests
# ---------------------------------------------------------------------------


def test_kraken_v7_commands_ckpt_resume_and_safetensors_inspection(tmp_path: Path):
    cmd_v7 = build_ketos_train_command(
        train_data="train.arrow",
        val_data="val.arrow",
        base_model="ppocrv6_small.safetensors",
        resize="new",
        precision="bf16-mixed",
        workers=4,
        device="cuda:0",
        kraken_v7=True,
    )
    train_idx = cmd_v7.index("train")
    assert cmd_v7.index("-d") < train_idx
    assert cmd_v7.index("--precision") < train_idx
    assert cmd_v7.index("--workers") < train_idx
    assert "--load" in cmd_v7 and cmd_v7[-1] == "train.arrow"

    cmd_v7_manifest = build_ketos_train_command(
        train_data="train_manifest.txt",
        val_data="val_manifest.txt",
        base_model="ppocrv6_small.safetensors",
        kraken_v7=True,
    )
    assert "-t" in cmd_v7_manifest and "train_manifest.txt" in cmd_v7_manifest

    cmd_resume = build_ketos_train_command_auto(
        train_data="train.arrow",
        resume_checkpoint="checkpoint_8.ckpt",
        precision="bf16-mixed",
        kraken_v7=True,
    )
    assert "--resume" in cmd_resume and "checkpoint_8.ckpt" in cmd_resume

    # Checkpoint resume resolution across .safetensors and .ckpt
    cdir = tmp_path / "ckpts"
    cdir.mkdir()
    (cdir / "stage_a_3.safetensors").write_text("w3")
    (cdir / "stage_a_9.safetensors").write_text("w9")
    (cdir / "stage_a_best.safetensors").write_text("wb")
    assert find_latest_checkpoint(cdir, prefix="stage_a").name == "stage_a_9.safetensors"

    cdir2 = tmp_path / "ckpts_lightning"
    cdir2.mkdir()
    (cdir2 / "papyri_ec_4.ckpt").write_text("ckpt4")
    (cdir2 / "papyri_ec_11.ckpt").write_text("ckpt11")
    assert find_latest_checkpoint(cdir2, prefix="papyri_ec").name == "papyri_ec_11.ckpt"

    # Minimal valid binary safetensors header test (offline, no kraken runtime required)
    sf_path = tmp_path / "ppocrv6_small.safetensors"
    header = {
        "__metadata__": {
            "model_type": "ppocrv6",
            "one_channel_mode": "RGB",
            "input_height": "48",
            "codec": json.dumps({"Α": 1, "Β": 2, "Σ": 3}),
        },
        "conv1.weight": {"dtype": "F32", "shape": [16, 3, 3, 3], "data_offsets": [0, 0]},
    }
    header_bytes = json.dumps(header).encode("utf-8")
    sf_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)

    inspected = inspect_mlmodel(sf_path)
    assert inspected.is_binarized is False
    assert "PP-OCRv6" in inspected.input_mode
    assert inspected.input_height == 48
    assert inspected.codec_size == 3
