"""Unit tests for EpiDoc/INTF XML parsing, PAGE/ALTO round-trip, alignment, and dual splits."""

from pathlib import Path

from papyri_htr.alignment import (
    _filter_micro_baselines,
    align_lines_to_transcription,
    sort_lines_reading_order,
)
from papyri_htr.normalization import (
    COMBINING_DIAERESIS,
    COMBINING_OVERLINE,
    COMBINING_UNDERDOT,
    HIGH_STOP,
    LACUNA_MARKER,
)
from papyri_htr.splits import (
    FolioRecord,
    build_dual_splits,
    build_stage_a_splits,
    write_split_manifests,
)
from papyri_htr.xml_parsers import (
    PageDocument,
    PageLine,
    TranscriptionLine,
    parse_epidoc_xml,
    parse_intf_xml,
    read_pagexml,
    split_tei_by_page,
    write_altoxml,
    write_pagexml,
)

SAMPLE_EPIDOC = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <div type="edition" xml:lang="grc">
        <ab>
          <lb n="1"/><supplied reason="lost">εν αρχ</supplied>η ην ο <unclear>λο</unclear>γος
          <lb n="2"/><hi rend="supraline">θς</hi> <gap reason="illegible" quantity="2" unit="character"/> <choice><reg>και</reg><orig>κε</orig></choice> <hi rend="diaeresis">ι</hi>ησους
        </ab>
      </div>
    </body>
  </text>
</TEI>
"""

SAMPLE_EPIDOC_RV = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <div type="edition" xml:lang="grc">
        <div type="textpart" n="r"><head>r</head><ab><lb n="1"/>ΠΡΩΤΟΣ</ab></div>
        <div type="textpart" n="v"><head>v</head><ab><lb n="1"/>ΔΕΥΤΕΡΟΣ</ab></div>
      </div>
    </body>
  </text>
</TEI>
"""

SAMPLE_INTF = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <pb n="1r"/>
      <lb n="1"/><w><abbr type="nomSac"><hi rend="overline">κς</hi></abbr></w> <w>ειπεν</w><pc>·</pc>
      <lb n="2"/><gap reason="lacuna" unit="character" quantity="4"/><w><unclear>α</unclear>μην</w>
      <lb n="3"/><app><rdg type="orig" hand="firsthand"><w>εγεννησεν</w></rdg><rdg type="corr" hand="corrector2"><w>εγεννησε</w></rdg></app>
      <lb n="4"/><supplied reason="unspecified">κρυπτον</supplied> <w>φως</w>
    </body>
  </text>
</TEI>
"""


def test_parse_epidoc_xml():
    lines = parse_epidoc_xml(SAMPLE_EPIDOC, manuscript_id="POxy_demo")
    assert len(lines) == 2
    assert lines[0].line_number == "1"
    assert lines[0].normalized_text == f"{LACUNA_MARKER}ΗΗΝΟΛ{COMBINING_UNDERDOT}Ο{COMBINING_UNDERDOT}ΓΟΣ"
    assert lines[1].normalized_text == (
        f"Θ{COMBINING_OVERLINE}Σ{COMBINING_OVERLINE}..ΚΕΙ{COMBINING_DIAERESIS}ΗΣΟΥΣ"
    )


def test_parse_epidoc_recto_verso_and_head_skip():
    pages = split_tei_by_page(SAMPLE_EPIDOC_RV, manuscript_id="POxy_rv", source_format="epidoc")
    assert list(pages.keys()) == ["r", "v"]
    assert [ln.normalized_text for ln in pages["r"]] == ["ΠΡΩΤΟΣ"]
    assert [ln.normalized_text for ln in pages["v"]] == ["ΔΕΥΤΕΡΟΣ"]


def test_parse_intf_xml_including_orig_app_and_unspecified_supplied():
    lines = parse_intf_xml(SAMPLE_INTF, manuscript_id="P66")
    assert len(lines) == 4
    assert lines[0].normalized_text == f"Κ{COMBINING_OVERLINE}Σ{COMBINING_OVERLINE}ΕΙΠΕΝ{HIGH_STOP}"
    assert lines[1].normalized_text == f"{LACUNA_MARKER}Α{COMBINING_UNDERDOT}ΜΗΝ"
    assert lines[2].normalized_text == "ΕΓΕΝΝΗΣΕΝ"
    assert lines[3].normalized_text == f"{LACUNA_MARKER}ΦΩΣ"


def test_pagexml_and_altoxml_export_roundtrip(tmp_path: Path):
    doc = PageDocument(
        image_filename="P66_f001r.jpg",
        image_width=1200,
        image_height=1800,
        manuscript_id="P66",
        folio_id="P66_f001r",
        lines=[
            PageLine(
                line_id="l001",
                baseline=[(100, 200), (900, 205)],
                boundary=[(95, 175), (905, 180), (905, 225), (95, 220)],
                text=f"Θ{COMBINING_OVERLINE}Σ{COMBINING_OVERLINE}ΕΝΑΡΧΗ",
                confidence=0.94,
            ),
        ],
    )
    page_xml = write_pagexml(doc, tmp_path / "P66_f001r.xml")
    alto_xml = write_altoxml(doc, tmp_path / "P66_f001r_alto.xml")
    assert page_xml.exists()
    assert alto_xml.exists()

    reloaded = read_pagexml(page_xml)
    assert reloaded.image_filename == "P66_f001r.jpg"
    assert len(reloaded.lines) == 1
    assert reloaded.lines[0].text == doc.lines[0].text
    assert reloaded.lines[0].baseline == doc.lines[0].baseline


def test_multicolumn_sort_wide_header_and_no_draft_leakage():
    xml_lines = parse_epidoc_xml(SAMPLE_EPIDOC, manuscript_id="POxy_demo")
    # Unmatched noise line MUST have text cleared to "" (never leak raw draft OCR!)
    det = [
        PageLine(
            line_id="d1",
            baseline=[(100, 200), (800, 200)],
            boundary=[(100, 180), (800, 180), (800, 220), (100, 220)],
            text="HHNOΛOΓOC",  # Latin homoglyphs should still match via homoglyph folding!
        ),
        PageLine(
            line_id="d_noise",
            baseline=[(100, 260), (300, 260)],
            boundary=[(100, 250), (300, 250), (300, 270), (100, 270)],
            text="אMENI_NOISE",
        ),
        PageLine(
            line_id="d2",
            baseline=[(100, 320), (800, 320)],
            boundary=[(100, 300), (800, 300), (800, 340), (100, 340)],
            text="ΘΣΚΕΙΗΣΟΥΣ",
        ),
    ]
    aligned, report = align_lines_to_transcription(det, xml_lines, review_similarity_threshold=0.7)
    assert report.method == "ocr_guided"
    assert report.aligned_count == 2
    assert aligned[0].xml_line_number == "1"
    assert aligned[1].needs_review is True
    assert aligned[1].text == ""  # CRITICAL: draft OCR must never poison ground truth
    assert aligned[2].xml_line_number == "2"

    # Micro-baseline filter drops stray specks < 12px
    micro = PageLine(line_id="tiny", baseline=[(10, 10), (14, 10)], boundary=[])
    ok_line = PageLine(line_id="ok", baseline=[(10, 50), (200, 50)], boundary=[])
    assert [ln.line_id for ln in _filter_micro_baselines([micro, ok_line])] == ["ok"]

    # Three-column Codex Vaticanus layout MUST NOT collapse when a wide header spans columns 1-3
    three_col = []
    for c_idx, x0 in enumerate((100, 500, 900), start=1):
        for r_idx in range(4):
            three_col.append(
                PageLine(
                    line_id=f"c{c_idx}_r{r_idx}",
                    baseline=[(x0, 200 + r_idx * 40), (x0 + 250, 200 + r_idx * 40)],
                    boundary=[],
                )
            )
    three_col.append(PageLine(line_id="hdr", baseline=[(90, 80), (1180, 80)], boundary=[]))
    ordered = sort_lines_reading_order(three_col)
    col_ids = list(dict.fromkeys(ln.region_id for ln in ordered))
    assert len(col_ids) == 3
    body_ids = [ln.line_id for ln in ordered if ln.line_id != "hdr"]
    assert body_ids == [
        f"c{c}_r{r}" for c in (1, 2, 3) for r in range(4)
    ]

    # Margin speck cluster (<3 lines) is ignored when matching K major columns
    det_with_margin = three_col + [
        PageLine(line_id="mg1", baseline=[(1300, 250), (1340, 250)], boundary=[], text="Α"),
    ]
    xml_3col = [
        TranscriptionLine(str(r + 1), "ΑΒΓ", "ΑΒΓ", column_id=str(c))
        for c in (1, 2, 3)
        for r in range(4)
    ]
    al_3, rep_3 = align_lines_to_transcription(det_with_margin, xml_3col, column_aware=True)
    assert rep_3.method.startswith("column_")
    mg = [ln for ln in al_3 if ln.line_id == "mg1"][0]
    assert mg.text == "" and mg.needs_review is True


def test_dual_splits_and_stage_a_splits(tmp_path: Path):
    records = [
        FolioRecord("P46", f"P46_f{i}", f"/data/P46_f{i}.xml", line_count=25) for i in range(6)
    ] + [
        FolioRecord("P66", f"P66_f{i}", f"/data/P66_f{i}.xml", line_count=20) for i in range(6)
    ] + [
        FolioRecord("P75", f"P75_f{i}", f"/data/P75_f{i}.xml", line_count=30) for i in range(4)
    ]

    res = build_dual_splits(records, held_out_manuscripts=["P75"], seen_folio_val_fraction=0.2, seed=42)
    train_ms = {r.manuscript_id for r in res.train}
    val_ms = {r.manuscript_id for r in res.val_seen_hands}
    test_ms = {r.manuscript_id for r in res.test_unseen_hands}

    assert test_ms == {"P75"}
    assert test_ms.isdisjoint(train_ms)
    assert test_ms.isdisjoint(val_ms)

    train_folios = {r.folio_id for r in res.train}
    val_folios = {r.folio_id for r in res.val_seen_hands}
    assert train_folios.isdisjoint(val_folios)
    assert len(res.val_seen_hands) >= 2

    manifests = write_split_manifests(res, tmp_path / "splits")
    assert manifests["train"].exists()
    assert manifests["val_seen_hands"].exists()
    assert manifests["test_unseen_hands"].exists()
    assert manifests["summary"].exists()

    sa_paths = [f"/a/GA05_{i}v.xml" for i in range(10)] + [f"/a/GA03_{i}.xml" for i in range(10)]
    sa_train, sa_val = build_stage_a_splits(sa_paths, val_fraction=0.2, seed=42)
    assert set(sa_train).isdisjoint(set(sa_val))
    assert any("GA05_" in p for p in sa_val)
    assert any("GA03_" in p for p in sa_val)
