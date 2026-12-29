"""End-to-end papyrus inference and annotated visual overlay rendering.

Runs Kraken's pretrained baseline segmenter (``blla.mlmodel``) + a custom
trained early Christian Greek papyri recognition model, and exports:
1. Diplomatic NFD uppercase text transcript (.txt)
2. PAGE XML (eScriptorium & Kraken compatible)
3. ALTO v4 XML (eScriptorium & Kraken compatible)
4. High-resolution visual overlay PNG showing baselines, line boxes, line IDs,
   confidence indicators, and rendered diplomatic transcriptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .alignment import sort_lines_reading_order
from .normalization import NormalizationConfig, normalize_leiden_diplomatic
from .xml_parsers import PageDocument, PageLine, write_altoxml, write_pagexml


@dataclass
class InferenceOutputs:
    """File paths generated for a single transcribed papyrus image."""

    document: PageDocument
    transcript_txt: Path
    pagexml_path: Path
    altoxml_path: Path
    overlay_png: Path


def _load_greek_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Attempt to load a Unicode font supporting Greek + combining marks (DejaVu / Noto / Arial)."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",        # Linux / Google Colab default
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",   # macOS
        "/System/Library/Fonts/Supplemental/DejaVuSans.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_visual_overlay(
    image_path: str | Path,
    doc: PageDocument,
    output_png: str | Path,
    *,
    show_side_panel: bool = True,
    font_size: int = 18,
) -> Path:
    """Render baselines, bounding polygons, line indices, and diplomatic transcript overlay."""
    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_greek_font(size=font_size)

    for idx, ln in enumerate(doc.lines, start=1):
        # Color by confidence (green >= 0.85, amber >= 0.65, red < 0.65, cyan if unknown)
        if ln.confidence is None:
            color = (0, 200, 255)
        elif ln.confidence >= 0.85:
            color = (46, 204, 113)
        elif ln.confidence >= 0.65:
            color = (243, 156, 18)
        else:
            color = (231, 76, 60)

        if len(ln.boundary) >= 3:
            draw.polygon(ln.boundary, fill=(*color, 38), outline=(*color, 180))

        if len(ln.baseline) >= 2:
            draw.line(ln.baseline, fill=(*color, 235), width=3)

        anchor = ln.baseline[0] if ln.baseline else (ln.boundary[0] if ln.boundary else (10, 10 * idx))
        badge_pos = (max(2, anchor[0] - 28), max(2, anchor[1] - font_size // 2))
        draw.rectangle(
            [badge_pos[0] - 2, badge_pos[1] - 2, badge_pos[0] + 26, badge_pos[1] + font_size + 2],
            fill=(20, 20, 20, 200),
        )
        draw.text(badge_pos, str(idx), fill=(255, 255, 255, 255), font=font)

    composited = Image.alpha_composite(base_img, overlay).convert("RGB")

    if not show_side_panel:
        composited.save(out_path)
        return out_path

    # Append a clean white side panel listing the diplomatic NFD transcription aligned by line number
    panel_width = max(520, int(composited.width * 0.55))
    panel_height = max(composited.height, 80 + len(doc.lines) * (font_size + 14))
    canvas = Image.new("RGB", (composited.width + panel_width, panel_height), (250, 249, 246))
    canvas.paste(composited, (0, 0))

    pdraw = ImageDraw.Draw(canvas)
    x_text = composited.width + 20
    pdraw.text((x_text, 16), f"Diplomatic Transcript ({doc.folio_id or doc.image_filename})", fill=(25, 25, 25), font=font)
    pdraw.line([(x_text, 44), (canvas.width - 20, 44)], fill=(180, 180, 180), width=1)

    y = 58
    for idx, ln in enumerate(doc.lines, start=1):
        conf_txt = f" [{ln.confidence:.2f}]" if ln.confidence is not None else ""
        row = f"{idx:02d}  {ln.text}{conf_txt}"
        pdraw.text((x_text, y), row, fill=(20, 20, 20), font=font)
        y += font_size + 14

    canvas.save(out_path)
    return out_path


def transcribe_papyrus_image(
    image_path: str | Path,
    rec_model_path: str | Path,
    output_dir: str | Path,
    *,
    seg_model_path: str | Path | None = None,
    device: str = "cuda:0",
    config: NormalizationConfig | None = None,
    manuscript_id: str = "",
) -> InferenceOutputs:
    """Run Kraken baseline segmentation (blla) + custom recognition on a papyrus photo.

    Requires ``kraken`` to be installed (standard on the Google Colab Pro notebook).
    """
    from kraken import blla
    from kraken.lib import vgsl

    from .kraken_utils import load_kraken_recognizer

    img_path = Path(image_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    im = Image.open(img_path).convert("RGB")

    # Load baseline segmenter (default built-in blla.mlmodel if not explicitly provided)
    seg_model = vgsl.TorchVGSLModel.load_model(str(seg_model_path)) if seg_model_path else None
    seg_result = blla.segment(im, model=seg_model, device=device)

    rec_predict = load_kraken_recognizer(
        rec_model_path,
        device=device,
        config=config,
        restrict_to_greek=True,
    )
    preds = rec_predict(im, seg_result)

    raw_lines: list[PageLine] = []
    for idx, rec in enumerate(preds, start=1):
        baseline = [(int(x), int(y)) for x, y in (rec.baseline or [])]
        boundary = [(int(x), int(y)) for x, y in (rec.boundary or [])]
        conf = (
            float(sum(rec.confidences) / len(rec.confidences))
            if getattr(rec, "confidences", None)
            else None
        )
        text = rec.prediction or ""
        if config is not None:
            from .normalization import fold_visual_homoglyphs_to_greek

            text = fold_visual_homoglyphs_to_greek(
                text, use_lunate_sigma=config.use_lunate_sigma
            )
            text = normalize_leiden_diplomatic(text, config=config, is_plain_leiden=False)
        raw_lines.append(
            PageLine(
                line_id=f"line_{idx:03d}",
                baseline=baseline,
                boundary=boundary,
                text=text,
                confidence=conf,
            )
        )

    ordered_lines = sort_lines_reading_order(raw_lines)
    doc = PageDocument(
        image_filename=img_path.name,
        image_width=im.width,
        image_height=im.height,
        lines=ordered_lines,
        manuscript_id=manuscript_id or img_path.stem,
        folio_id=img_path.stem,
    )

    stem = img_path.stem
    txt_path = out_dir / f"{stem}_diplomatic.txt"
    pagexml_path = out_dir / f"{stem}_page.xml"
    altoxml_path = out_dir / f"{stem}_alto.xml"
    overlay_path = out_dir / f"{stem}_overlay.png"

    txt_lines = [f"{i:02d}\t{ln.text}" for i, ln in enumerate(doc.lines, start=1)]
    txt_path.write_text("\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8")
    write_pagexml(doc, pagexml_path)
    write_altoxml(doc, altoxml_path)
    render_visual_overlay(img_path, doc, overlay_path)

    return InferenceOutputs(
        document=doc,
        transcript_txt=txt_path,
        pagexml_path=pagexml_path,
        altoxml_path=altoxml_path,
        overlay_png=overlay_path,
    )
