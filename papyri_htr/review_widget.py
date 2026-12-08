"""Lightweight interactive ipywidgets line-review & spot-correction UI for Google Colab.

Designed for Stage B of the early Christian papyri pipeline:
- Displays cropped papyrus line strips with the Kraken baseline overlaid so you
  can verify both segmentation quality and transcription accuracy at a glance.
- Filters to flagged/low-confidence alignments by default (or lets you review all lines).
- Provides one-click papyrological quick-insert buttons for combining underdot (̣),
  combining overline (̄), diaeresis (̈), lacuna (…), trace dot (.), high stop (·),
  and apostrophe (ʼ).
- Saves edits directly back to Kraken/eScriptorium-compatible PAGE XML & ALTO XML.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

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
)
from .xml_parsers import PageDocument, PageLine, write_altoxml, write_pagexml


def crop_line_preview(
    image: Image.Image,
    line: PageLine,
    *,
    pad_x: int = 24,
    pad_y: int = 20,
    draw_baseline: bool = True,
    max_width: int = 1100,
) -> Image.Image:
    """Crop a single segmented papyrus line with optional baseline overlay for visual review."""
    pts = line.boundary or line.baseline
    if not pts:
        return image.copy()

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs) - pad_x)
    y0 = max(0, min(ys) - pad_y)
    x1 = min(image.width, max(xs) + pad_x)
    y1 = min(image.height, max(ys) + pad_y)

    # Ensure minimum crop height around baseline-only lines
    if (y1 - y0) < 40:
        mid_y = (y0 + y1) // 2
        y0 = max(0, mid_y - 36)
        y1 = min(image.height, mid_y + 36)

    crop = image.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))).convert("RGB")
    if draw_baseline and len(line.baseline) >= 2:
        draw = ImageDraw.Draw(crop)
        shifted = [(px - x0, py - y0) for px, py in line.baseline]
        draw.line(shifted, fill=(0, 210, 255), width=2)

    if crop.width > max_width:
        ratio = max_width / crop.width
        crop = crop.resize((max_width, max(1, int(crop.height * ratio))), Image.Resampling.LANCZOS)
    return crop


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def launch_colab_review_widget(
    doc: PageDocument,
    image_path: str | Path,
    pagexml_out: str | Path,
    *,
    altoxml_out: str | Path | None = None,
    only_flagged: bool = True,
    config: NormalizationConfig | None = None,
    on_save: Callable[[PageDocument], None] | None = None,
):
    """Launch an interactive ipywidgets reviewer inside Google Colab / Jupyter.

    Returns the root ``ipywidgets.VBox`` container (and displays it automatically
    when running inside IPython/Colab).
    """
    import ipywidgets as widgets
    from IPython.display import display

    if config is None:
        config = NormalizationConfig()

    pil_img = Image.open(image_path).convert("RGB")

    def _active_indices() -> list[int]:
        if only_flagged_cb.value:
            idxs = [i for i, ln in enumerate(doc.lines) if ln.needs_review]
            return idxs if idxs else list(range(len(doc.lines)))
        return list(range(len(doc.lines)))

    only_flagged_cb = widgets.Checkbox(
        value=only_flagged,
        description="Show only flagged lines",
        indent=False,
    )
    status_html = widgets.HTML()
    img_widget = widgets.Image(format="png")
    text_input = widgets.Text(
        description="Text (NFD):",
        layout=widgets.Layout(width="95%"),
        style={"description_width": "85px"},
    )
    feedback_html = widgets.HTML()

    state = {"pos": 0, "deleted": set()}

    def _current_line_index() -> int | None:
        idxs = [i for i in _active_indices() if i not in state["deleted"]]
        if not idxs:
            return None
        state["pos"] = max(0, min(state["pos"], len(idxs) - 1))
        return idxs[state["pos"]]

    def _render() -> None:
        idxs = [i for i in _active_indices() if i not in state["deleted"]]
        if not idxs:
            status_html.value = "<b>All lines reviewed or removed.</b> Click <i>Save XML</i> to write files."
            text_input.value = ""
            return

        state["pos"] = max(0, min(state["pos"], len(idxs) - 1))
        line_idx = idxs[state["pos"]]
        ln = doc.lines[line_idx]

        score_str = f"{ln.alignment_score:.2f}" if ln.alignment_score is not None else "n/a"
        xml_ln = ln.xml_line_number or "-"
        flag_badge = (
            "<span style='color:#d9534f;font-weight:bold;'>FLAGGED</span>"
            if ln.needs_review
            else "<span style='color:#2e8b57;font-weight:bold;'>OK</span>"
        )
        status_html.value = (
            f"<b>Line {state['pos'] + 1} / {len(idxs)}</b> "
            f"(id: <code>{ln.line_id}</code>, XML line: <code>{xml_ln}</code>, "
            f"align score: <code>{score_str}</code>, status: {flag_badge})"
        )
        preview = crop_line_preview(pil_img, ln)
        img_widget.value = _pil_to_png_bytes(preview)
        text_input.value = ln.text

    def _commit_current(mark_reviewed: bool = True) -> None:
        line_idx = _current_line_index()
        if line_idx is None:
            return
        norm = normalize_leiden_diplomatic(text_input.value, config=config, is_plain_leiden=True)
        doc.lines[line_idx].text = norm
        text_input.value = norm
        if mark_reviewed:
            doc.lines[line_idx].needs_review = False

    def _insert_token(token: str):
        def _handler(_btn):
            text_input.value = text_input.value + token

        return _handler

    # Quick-insert papyrological symbol toolbar
    quick_buttons = []
    for label, tok in [
        ("̣ Underdot", COMBINING_UNDERDOT),
        ("̄ Overline", COMBINING_OVERLINE),
        ("̈ Diaeresis", COMBINING_DIAERESIS),
        ("… Lacuna", LACUNA_MARKER),
        (". Trace", ILLEGIBLE_TRACE),
        ("· High Stop", HIGH_STOP),
        ("ʼ Apostrophe", APOSTROPHE),
    ]:
        btn = widgets.Button(description=label, layout=widgets.Layout(width="auto"))
        btn.on_click(_insert_token(tok))
        quick_buttons.append(btn)

    prev_btn = widgets.Button(description="◀ Prev")
    approve_next_btn = widgets.Button(description="✓ Approve & Next ▶", button_style="success")
    normalize_btn = widgets.Button(description="Normalize NFD", button_style="info")
    delete_btn = widgets.Button(description="✕ Drop Line", button_style="warning")
    save_btn = widgets.Button(description="💾 Save PAGE / ALTO XML", button_style="primary")

    def _on_prev(_btn):
        _commit_current(mark_reviewed=False)
        state["pos"] = max(0, state["pos"] - 1)
        _render()

    def _on_approve_next(_btn):
        _commit_current(mark_reviewed=True)
        state["pos"] += 1
        _render()

    def _on_normalize(_btn):
        text_input.value = normalize_leiden_diplomatic(text_input.value, config=config, is_plain_leiden=True)

    def _on_delete(_btn):
        line_idx = _current_line_index()
        if line_idx is not None:
            state["deleted"].add(line_idx)
            feedback_html.value = f"<small>Dropped line <code>{doc.lines[line_idx].line_id}</code> (will be excluded on Save).</small>"
            _render()

    def _on_save(_btn):
        _commit_current(mark_reviewed=False)
        kept = [ln for i, ln in enumerate(doc.lines) if i not in state["deleted"] and ln.text.strip()]
        export_doc = PageDocument(
            image_filename=doc.image_filename,
            image_width=doc.image_width,
            image_height=doc.image_height,
            lines=kept,
            manuscript_id=doc.manuscript_id,
            folio_id=doc.folio_id,
        )
        p_out = write_pagexml(export_doc, pagexml_out)
        msg = f"<b>Saved PAGE XML:</b> <code>{p_out}</code> ({len(kept)} lines)"
        if altoxml_out is not None:
            a_out = write_altoxml(export_doc, altoxml_out)
            msg += f" &nbsp;|&nbsp; <b>ALTO XML:</b> <code>{a_out}</code>"
        feedback_html.value = msg
        if on_save is not None:
            on_save(export_doc)

    prev_btn.on_click(_on_prev)
    approve_next_btn.on_click(_on_approve_next)
    normalize_btn.on_click(_on_normalize)
    delete_btn.on_click(_on_delete)
    save_btn.on_click(_on_save)
    only_flagged_cb.observe(lambda _chg: _render(), names="value")

    ui = widgets.VBox(
        [
            widgets.HBox([only_flagged_cb, status_html]),
            img_widget,
            text_input,
            widgets.HBox(quick_buttons),
            widgets.HBox([prev_btn, approve_next_btn, normalize_btn, delete_btn, save_btn]),
            feedback_html,
        ]
    )
    _render()
    display(ui)
    return ui
