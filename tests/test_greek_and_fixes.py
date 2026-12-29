"""Tests for NTVMR data.manuscript/protected fixes, IIIF bifolium splitting, Figshare side pairing,
Greek-only safetensors pruning, constrained decoder, T4/A100 precision, and notebook validation."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pytest

from papyri_htr.download import (
    _select_best_figshare_images_by_side,
    download_dclp_entry,
    download_ntvmr_manuscript,
    fetch_ntvmr_manuscript_pages,
    match_folio_to_canvas_with_crop,
    normalize_folio_key,
    parse_iiif_manifest,
)
from papyri_htr.kraken_utils import (
    build_greek_codec,
    detect_colab_precision,
    inspect_mlmodel,
    make_greek_constrained_decoder,
    prune_safetensors_to_greek_codec,
    verify_greek_only_model,
)
from papyri_htr.normalization import NormalizationConfig


def _make_jpeg_bytes(width: int = 800, height: int = 400) -> bytes:
    im = Image.new("RGB", (width, height), color=(215, 198, 170))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _Resp:
    def __init__(self, status_code: int = 200, body=b""):
        self.status_code = status_code
        if isinstance(body, (dict, list)):
            self._b = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            self._b = body.encode("utf-8")
        else:
            self._b = body
        self.content = self._b

    @property
    def text(self) -> str:
        return self._b.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)


class _Sess:
    def __init__(self, routes: dict[str, _Resp]):
        self.routes = routes
        self.calls: list[str] = []

    def get(self, url: str, **kwargs):
        self.calls.append(url)
        return self.routes.get(url, _Resp(404, f"Missing {url}"))


def test_ntvmr_real_envelope_no_detail_html_error_and_protected_filtering(tmp_path: Path):
    # 1. HTML help/error page must raise instead of silently returning []
    html_sess = _Sess(
        {
            "https://ntvmr.uni-muenster.de/community/vmr/api/metadata/manuscript/get/?docID=10046&format=json": _Resp(
                200, "<html><body><h1>manuscript/get</h1></body></html>"
            )
        }
    )
    with pytest.raises(RuntimeError, match="HTML"):
        fetch_ntvmr_manuscript_pages(10046, session=html_sess, delay_sec=0.0)

    # 2. Real NTVMR JSON envelope (data.manuscript.pages.page) + protected filtering + webFriendlyURL preference
    nt_payload = {
        "status": "success",
        "data": {
            "manuscript": {
                "docID": 10046,
                "pages": {
                    "page": [
                        {
                            "pageID": "10",
                            "folio": "8r",
                            "transcriptions": [{"id": 1}],
                            "images": {
                                "image": [
                                    {
                                        "protected": True,
                                        "uri": "https://ntvmr.uni-muenster.de/community/images/protected2.png",
                                    },
                                    {
                                        "protected": False,
                                        "uri": "https://ntmss.info/images/full/10046/T0005249-2.jpg",
                                        "webFriendlyURL": "https://ntmss.info/images/webfriendly/10046/T0005249-2.jpg",
                                    },
                                ]
                            },
                        },
                        {
                            "pageID": "11",
                            "folio": "8v",
                            "images": {
                                "image": {
                                    "protected": True,
                                    "uri": "https://ntvmr.uni-muenster.de/community/images/protected1.png",
                                }
                            },
                        },
                    ]
                },
            }
        },
    }
    sess = _Sess(
        {
            "https://ntvmr.uni-muenster.de/community/vmr/api/metadata/manuscript/get/?docID=10046&format=json": _Resp(
                200, nt_payload
            ),
            "https://ntvmr.uni-muenster.de/community/vmr/api/transcript/get/?docID=10046&pageID=10&format=teiraw": _Resp(
                200, '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><pb n="8r"/><lb/>ΔΩΡΕΑΣ</body></text></TEI>'
            ),
            "https://ntmss.info/images/webfriendly/10046/T0005249-2.jpg": _Resp(200, _make_jpeg_bytes()),
        }
    )
    pages = fetch_ntvmr_manuscript_pages(10046, session=sess, delay_sec=0.0)
    assert len(pages) == 2
    assert pages[0].image_url == "https://ntmss.info/images/webfriendly/10046/T0005249-2.jpg"
    assert pages[1].image_url is None  # protected lock icon skipped

    rep = download_ntvmr_manuscript(
        {"manuscript_id": "P46", "ntvmr_doc_id": 10046, "max_folios": 2},
        tmp_path / "img",
        tmp_path / "xml",
        delay_sec=0.0,
        session=sess,
    )
    assert rep.paired_folios == 1
    assert (tmp_path / "img/P46_8r.jpg").exists()


def test_digivatlib_p75_glass_prefix_and_p72_bifolium_split():
    assert normalize_folio_key("1A.7r") == "7r"
    assert normalize_folio_key("12B.14v") == "14v"

    mf = {
        "sequences": [
            {
                "canvases": [
                    {"label": "12-1", "images": [{"resource": {"@id": "https://img/spread_12_1.jpg"}}]},
                    {"label": "13", "images": [{"resource": {"@id": "https://img/single_13.jpg"}}]},
                ]
            }
        ]
    }
    cvs = parse_iiif_manifest(mf)
    cv_12, crop_12 = match_folio_to_canvas_with_crop("12", cvs, bifolium_split=True)
    cv_1, crop_1 = match_folio_to_canvas_with_crop("1", cvs, bifolium_split=True)
    cv_13, crop_13 = match_folio_to_canvas_with_crop("13", cvs, bifolium_split=True)
    assert cv_12 is not None and crop_12 == "left"
    assert cv_1 is not None and crop_1 == "right"
    assert cv_13 is not None and crop_13 is None


def test_figshare_color_dedup_and_empty_epidoc_rejected(tmp_path: Path):
    art = {
        "files": [
            {"name": "3528 →.jpg", "mimetype": "image/jpeg", "size": 10_000_000, "download_url": "https://f/r_col.jpg"},
            {"name": "3528 → bw.jpg", "mimetype": "image/jpeg", "size": 12_000_000, "download_url": "https://f/r_bw.jpg"},
            {"name": "POxy.v0050.n3528.a.01.hires.jpg", "mimetype": "image/jpeg", "size": 108_000, "download_url": "https://f/r_thumb.jpg"},
            {"name": "3528 ↓.jpg", "mimetype": "image/jpeg", "size": 9_500_000, "download_url": "https://f/v_col.jpg"},
        ]
    }
    chosen = _select_best_figshare_images_by_side(art)
    assert chosen["r"]["download_url"] == "https://f/r_col.jpg"
    assert chosen["v"]["download_url"] == "https://f/v_col.jpg"

    empty_xml = '<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader/><text><body><div type="edition"/></body></text></TEI>'
    rv_xml = (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div type="edition">'
        '<div type="textpart" n="r"><head>r</head><ab><lb n="1"/>ΕΝΑΡΧΗ</ab></div>'
        '<div type="textpart" n="v"><head>v</head><ab><lb n="1"/>ΟΛΟΓΟΣ</ab></div>'
        '</div></body></text></TEI>'
    )
    sess = _Sess(
        {
            "https://raw.githubusercontent.com/papyri/idp.data/master/DCLP/1/empty.xml": _Resp(200, empty_xml),
            "https://raw.githubusercontent.com/papyri/idp.data/master/DCLP/1/rv.xml": _Resp(200, rv_xml),
            "https://api.figshare.com/v2/articles/999": _Resp(200, art),
            "https://f/r_col.jpg": _Resp(200, _make_jpeg_bytes()),
            "https://f/v_col.jpg": _Resp(200, _make_jpeg_bytes()),
        }
    )

    rep_empty = download_dclp_entry(
        {"manuscript_id": "EmptyFrag", "figshare_article_id": 999, "idp_rel_path": "DCLP/1/empty.xml"},
        tmp_path / "img",
        tmp_path / "xml",
        delay_sec=0.0,
        session=sess,
    )
    assert rep_empty.paired_folios == 0 and rep_empty.images_downloaded == 0
    assert not list((tmp_path / "img").glob("EmptyFrag_*"))

    rep_rv = download_dclp_entry(
        {"manuscript_id": "GoodRV", "figshare_article_id": 999, "idp_rel_path": "DCLP/1/rv.xml"},
        tmp_path / "img",
        tmp_path / "xml",
        delay_sec=0.0,
        session=sess,
    )
    assert rep_rv.paired_folios == 2
    assert (tmp_path / "img/GoodRV_r.jpg").exists() and (tmp_path / "xml/GoodRV_r.xml").exists()
    assert (tmp_path / "img/GoodRV_v.jpg").exists() and (tmp_path / "xml/GoodRV_v.xml").exists()


def test_greek_pruning_constrained_decoder_and_precision_detection(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    # Create tiny mock PP-OCRv6 safetensors with mixed Latin + Greek + Hebrew codec
    src_codec = {"A": [1], "B": [2], "א": [3], "Α": [4], "Β": [5], "Σ": [6], "α": [7], "ϲ": [8]}
    uid = "test-uid"
    km = {
        uid: {
            "_kraken_min_version": "7.1.0",
            "_tasks": ["recognition"],
            "_model": "PPOCRv6Model",
            "variant": "small",
            "num_classes": 9,
            "height": 96,
            "codec": src_codec,
            "seg_type": "baselines",
            "one_channel_mode": "RGB",
        }
    }
    src_sf = tmp_path / "mock_base.safetensors"
    save_file(
        {
            f"{uid}.nn.head.fc.weight": torch.randn(9, 16),
            f"{uid}.nn.head.fc.bias": torch.randn(9),
        },
        str(src_sf),
        metadata={"kraken_meta": json.dumps(km)},
    )

    cfg = NormalizationConfig(use_lunate_sigma=False)
    dst_sf = tmp_path / "mock_greek.safetensors"
    prune_safetensors_to_greek_codec(src_sf, dst_sf, config=cfg, include_lowercase=False)

    info = inspect_mlmodel(dst_sf)
    assert info.codec_size == len(cfg.allowed_charset()) == 34
    assert info.input_height == 96
    assert info.is_binarized is False

    ok, bad = verify_greek_only_model(dst_sf, config=cfg)
    assert ok and bad == []

    # Base model fails Greek-only audit
    ok_base, bad_base = verify_greek_only_model(src_sf, config=cfg)
    assert not ok_base and "A" in bad_base and "א" in bad_base

    # Constrained decoder blocks disallowed Latin/Hebrew logits even when they dominate
    dec = make_greek_constrained_decoder(src_codec, config=cfg)
    probs = torch.zeros((1, 9, 3), dtype=torch.float32)
    probs[0, 1, 0] = 0.90  # Latin 'A' dominates -> must be masked out!
    probs[0, 4, 0] = 0.10  # Greek 'Α' allowed -> must win!
    probs[0, 3, 1] = 0.99  # Hebrew 'א' dominates -> must be masked out!
    probs[0, 0, 1] = 0.01  # blank allowed -> must win!
    probs[0, 6, 2] = 1.00  # Greek 'Σ' allowed
    decoded = dec(probs, torch.tensor([3]))
    assert [cls for cls, *_ in decoded[0]] == [4, 6]

    # T4 (sm_75) must select 16-mixed, A100/L4 (sm_80/sm_89) must select bf16-mixed
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            assert detect_colab_precision() == "16-mixed"
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            assert detect_colab_precision() == "bf16-mixed"
