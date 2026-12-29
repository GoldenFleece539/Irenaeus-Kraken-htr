"""Unit tests for dual-CER evaluation, overlay rendering, Kraken utils, and Colab notebooks."""

import json
from pathlib import Path

from PIL import Image

from papyri_htr.evaluation import evaluate_predictions
from papyri_htr.inference import render_visual_overlay
from papyri_htr.kraken_utils import (
    DEFAULT_PAPYRI_GRAYSCALE_VGSL,
    build_ketos_train_command,
    find_latest_checkpoint,
)
from papyri_htr.normalization import COMBINING_OVERLINE, COMBINING_UNDERDOT, LACUNA_MARKER
from papyri_htr.review_widget import crop_line_preview
from papyri_htr.xml_parsers import PageDocument, PageLine


def test_dual_cer_separates_base_letter_from_underdot_errors():
    gt = [
        f"ΕΝΑΡΧΗΘ{COMBINING_OVERLINE}Σ{COMBINING_OVERLINE}",
        f"{LACUNA_MARKER}Α{COMBINING_UNDERDOT}Β{COMBINING_UNDERDOT}ΓΔ",
    ]
    # Base letters are 100% correct, but underdots were missed!
    pred = [
        f"ΕΝΑΡΧΗΘ{COMBINING_OVERLINE}Σ{COMBINING_OVERLINE}",
        f"{LACUNA_MARKER}ΑΒΓΔ",
    ]
    rep = evaluate_predictions(gt, pred, split_name="test_unseen_hands")
    assert rep.base_letter_cer == 0.0
    assert rep.full_diplomatic_cer_nfd > 0.0
    assert rep.category_metrics["overlines"].f1 == 1.0
    assert rep.category_metrics["underdots"].recall == 0.0
    assert rep.category_metrics["lacunae"].f1 == 1.0
    assert rep.out_of_alphabet_chars == {}
    md = rep.to_markdown()
    assert "Base-Letter-Only CER" in md
    assert "Full Rich-Diplomatic CER" in md
    assert "Out-of-Alphabet Predicted Chars" in md


def test_overlay_and_crop_preview_rendering(tmp_path: Path):
    img_path = tmp_path / "sample_papyrus.png"
    Image.new("RGB", (800, 400), color=(215, 195, 160)).save(img_path)

    line = PageLine(
        line_id="l001",
        baseline=[(50, 120), (700, 125)],
        boundary=[(45, 95), (705, 100), (705, 145), (45, 140)],
        text=f"Θ{COMBINING_OVERLINE}Σ{COMBINING_OVERLINE}ΕΝΑΡΧΗ",
        confidence=0.91,
    )
    doc = PageDocument(
        image_filename=img_path.name,
        image_width=800,
        image_height=400,
        lines=[line],
        folio_id="sample_papyrus",
    )

    overlay_path = render_visual_overlay(img_path, doc, tmp_path / "overlay.png")
    assert overlay_path.exists()
    with Image.open(overlay_path) as ov:
        assert ov.width > 800  # includes side transcription panel

    crop = crop_line_preview(Image.open(img_path), line)
    assert crop.width > 0 and crop.height > 0


def test_kraken_utils_command_and_checkpoint_resume(tmp_path: Path):
    (tmp_path / "papyri_ec_4.mlmodel").write_text("dummy")
    (tmp_path / "papyri_ec_12.mlmodel").write_text("dummy")
    (tmp_path / "papyri_ec_best.mlmodel").write_text("dummy")

    latest = find_latest_checkpoint(tmp_path, prefix="papyri_ec")
    assert latest is not None and latest.name == "papyri_ec_12.mlmodel"

    cmd = build_ketos_train_command(
        train_data="train.arrow",
        val_data="val.arrow",
        base_model="base.mlmodel",
        resize="fail",
        precision="16-mixed",
        kraken_v7=True,
        epochs=40,
        warmup=80,
        cos_t_max=40,
    )
    assert "ketos" in cmd and "train" in cmd
    assert "-u" in cmd and "NFD" in cmd
    assert "--augment" in cmd
    assert "--resize" in cmd and "fail" in cmd
    assert "--warmup" in cmd and "80" in cmd
    assert "--cos-max" in cmd and "40" in cmd
    assert "-q" in cmd and "early" in cmd
    assert DEFAULT_PAPYRI_GRAYSCALE_VGSL.startswith("[1,120,0,1")


def test_colab_notebooks_are_valid_nbformat():
    import ast

    nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
    expected = [
        "00_download_datasets.ipynb",
        "01_data_prep_and_alignment.ipynb",
        "02_train_and_evaluate_kraken.ipynb",
        "03_inference_and_export.ipynb",
    ]
    for name in expected:
        p = nb_dir / name
        assert p.exists(), f"Missing notebook: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 4
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 3
        for idx, cell in enumerate(code_cells):
            py_lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("!")]
            ast.parse("".join(py_lines), filename=f"{name}:code_cell_{idx}")
