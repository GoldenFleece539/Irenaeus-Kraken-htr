"""Kraken model inspection, Greek codec pruning, constrained decoding, and Colab helpers.

Key papyrological safeguards:
1. Checks whether a candidate pretrained ``.mlmodel`` or ``.safetensors`` expects
   1-bit binarized images vs grayscale/RGB — binarization destroys faint ink and
   fiber cues on 2nd-4th c. papyri.
2. Parses Kraken 7 ``kraken_meta`` JSON properly inside ``.safetensors`` headers.
3. Prunes multilingual PP-OCRv6 ``.safetensors`` checkpoints down to strictly
   the Uppercase Greek Leiden NFD codec (or upper+lower Greek draft codec for
   two-pass alignment) so non-Greek Latin/Cyrillic/Hebrew tokens cannot be emitted.
4. Provides ``make_greek_constrained_decoder()`` and ``load_kraken_recognizer()``
   compatible with Kraken 7.x ``RecognitionTaskModel`` (``.safetensors``) and
   legacy Kraken 5/6 ``load_any`` + ``rpred`` (``.mlmodel``).
5. Detects Colab GPU capabilities accurately (Ampere/Ada/Hopper ``major>=8`` ->
   ``bf16-mixed``, Turing/Volta ``major==7`` (T4/V100) -> ``16-mixed``) and builds
   Kraken 7 ``ketos train`` commands with explicit ``--warmup``, ``--cos-max``,
   ``-q early``, and ``--min-epochs``.
"""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import struct
import unicodedata
from typing import Any

import numpy as np

from .normalization import NormalizationConfig


# Default 120px-tall grayscale VGSL CRNN with GroupNorm (captures tall papyrus
# lines with supralinear nomina sacra overlines and infralinear descenders).
DEFAULT_PAPYRI_GRAYSCALE_VGSL = (
    "[1,120,0,1 Cr3,3,32,1,1 Gn32 Cr3,3,32,1,1 Gn32 Mp2,2,2,2 "
    "Cr3,3,64,1,1 Gn32 Cr3,3,64,1,1 Gn32 Mp2,2,2,2 "
    "Cr3,3,128,1,1 Gn32 Cr3,3,128,1,1 Gn32 "
    "S1(1x0)1,3 Lbx200 Do0.1,2 Lbx200 Do0.1,2 Lbx200 Do]"
)

# Lowercase and lunate Greek variants included ONLY when building the draft alignment codec
_DRAFT_LOWERCASE_GREEK = "αβγδεζηθικλμνξοπρςσϲϹτυφχψω"

# Mapping from uppercase canonical Greek letters to lowercase/lunate counterparts in PP-OCRv6
_UPPER_TO_LOWER_GREEK: dict[str, tuple[str, ...]] = {
    "Α": ("α",),
    "Β": ("β",),
    "Γ": ("γ",),
    "Δ": ("δ",),
    "Ε": ("ε",),
    "Ζ": ("ζ",),
    "Η": ("η",),
    "Θ": ("θ",),
    "Ι": ("ι",),
    "Κ": ("κ",),
    "Λ": ("λ",),
    "Μ": ("μ",),
    "Ν": ("ν",),
    "Ξ": ("ξ",),
    "Ο": ("ο",),
    "Π": ("π",),
    "Ρ": ("ρ",),
    "Σ": ("ϲ", "σ", "ς", "Ϲ"),
    "Ϲ": ("ϲ", "σ", "ς", "Σ"),
    "Τ": ("τ",),
    "Υ": ("υ",),
    "Φ": ("φ",),
    "Χ": ("χ",),
    "Ψ": ("ψ",),
    "Ω": ("ω",),
}


def kraken_major_version() -> int | None:
    """Return the installed Kraken major version (e.g. 5, 6, 7), or None if unavailable."""
    ver_str: str | None = None
    try:
        ver_str = importlib.metadata.version("kraken")
    except Exception:
        try:
            import kraken

            ver_str = getattr(kraken, "__version__", None)
        except Exception:
            ver_str = None
    if not ver_str:
        return None
    m = re.match(r"^\s*(\d+)", str(ver_str))
    return int(m.group(1)) if m else None


@dataclass
class ModelInspection:
    """Summary of a Kraken checkpoint's input mode and alphabet."""

    path: str
    spec: str
    input_mode: str          # "1-bit (BINARIZED)", "grayscale (L)", "RGB", or "RGB (PP-OCRv6)"
    is_binarized: bool
    input_height: int | None
    codec_size: int
    sample_chars: str


def _extract_codec_chars(codec_obj: Any) -> list[str]:
    if codec_obj is None:
        return []
    c2l = getattr(codec_obj, "c2l", None)
    if isinstance(c2l, dict):
        return sorted(str(k) for k in c2l.keys())
    if isinstance(codec_obj, dict):
        if "c2l" in codec_obj and isinstance(codec_obj["c2l"], dict):
            return sorted(str(k) for k in codec_obj["c2l"].keys())
        return sorted(str(k) for k in codec_obj.keys())
    if isinstance(codec_obj, list):
        return sorted(str(x) for x in codec_obj)
    return []


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read raw JSON header dictionary from a ``.safetensors`` file without loading tensors."""
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ValueError(f"Invalid safetensors file (too small): {path}")
        header_len = struct.unpack("<Q", prefix)[0]
        file_size = path.stat().st_size
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"Corrupt safetensors header length in {path}")
        header_bytes = fh.read(header_len)
    return json.loads(header_bytes.decode("utf-8"))


def _unwrap_kraken_safetensors_meta(meta: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Return ``(uid, model_meta_dict)`` from Kraken 7 ``kraken_meta`` JSON or flat legacy meta."""
    raw_km = meta.get("kraken_meta")
    if isinstance(raw_km, str) and raw_km.strip():
        try:
            parsed = json.loads(raw_km)
            if isinstance(parsed, dict) and parsed:
                # Pick first recognition model if multiple exist
                for uid, entry in parsed.items():
                    if isinstance(entry, dict) and "recognition" in (entry.get("_tasks") or []):
                        return str(uid), entry
                uid, entry = next(iter(parsed.items()))
                if isinstance(entry, dict):
                    return str(uid), entry
        except Exception:
            pass
    return None, meta


def _extract_model_codec_dict(model_path: str | Path) -> dict[str, list[int]]:
    """Extract ``c2l`` dict (``char -> list[int]``) from a ``.safetensors`` or ``.mlmodel`` file."""
    path = Path(model_path)
    if path.suffix.lower() == ".safetensors":
        header = _read_safetensors_header(path)
        meta = header.get("__metadata__", {}) or {}
        _, model_meta = _unwrap_kraken_safetensors_meta(meta)
        raw_codec = model_meta.get("codec")
        if isinstance(raw_codec, str):
            raw_codec = json.loads(raw_codec)
        if isinstance(raw_codec, dict):
            if "c2l" in raw_codec and isinstance(raw_codec["c2l"], dict):
                raw_codec = raw_codec["c2l"]
            return {
                str(k): [int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)]
                for k, v in raw_codec.items()
            }
        return {}

    from kraken.lib import vgsl

    net = vgsl.TorchVGSLModel.load_model(str(path))
    codec_obj = getattr(net, "codec", None)
    c2l = getattr(codec_obj, "c2l", None)
    if isinstance(c2l, dict):
        return {str(k): [int(x) for x in v] for k, v in c2l.items()}
    return {}


def _inspect_safetensors_header(path: Path) -> ModelInspection:
    """Inspect a ``.safetensors`` model header (Kraken 7 ``kraken_meta`` or flat header)."""
    header = _read_safetensors_header(path)
    top_meta = header.get("__metadata__", {}) or {}
    _, meta = _unwrap_kraken_safetensors_meta(top_meta)

    spec = str(meta.get("spec", "") or "")
    model_type = str(meta.get("_model", "") or meta.get("model_type", "") or meta.get("arch", "") or "")
    one_ch_mode = meta.get("one_channel_mode")

    codec_chars: list[str] = []
    if "codec" in meta and meta["codec"] is not None:
        try:
            codec_parsed = json.loads(meta["codec"]) if isinstance(meta["codec"], str) else meta["codec"]
            codec_chars = _extract_codec_chars(codec_parsed)
        except Exception:
            codec_chars = []

    height: int | None = None
    channels: int | None = None
    m = re.match(r"\[(\d+),(\d+),(\d+),(\d+)", spec.strip())
    if m:
        height = int(m.group(2))
        channels = int(m.group(4))
    else:
        for k, v in header.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            shape = v.get("shape")
            if isinstance(shape, list) and len(shape) == 4 and shape[1] in (1, 3):
                channels = int(shape[1])
                break

    for hkey in ("height", "input_height"):
        if meta.get(hkey) is not None:
            try:
                height = int(meta[hkey])
                break
            except (TypeError, ValueError):
                pass

    lower_hint = f"{path.name} {model_type} {spec}".lower()
    if "ppocr" in lower_hint or "pp-ocr" in lower_hint:
        input_mode = "RGB (PP-OCRv6)"
        is_binarized = False
        spec_out = spec or model_type or "PP-OCRv6"
        height = height or 96
    elif channels == 3 or str(one_ch_mode).upper() == "RGB":
        input_mode = "RGB"
        is_binarized = False
        spec_out = spec or model_type or "safetensors-rgb"
    elif one_ch_mode == "L":
        input_mode = "grayscale (L)"
        is_binarized = False
        spec_out = spec or model_type or "safetensors-grayscale"
    else:
        if m and channels == 1:
            input_mode = "1-bit (BINARIZED)"
            is_binarized = True
        else:
            input_mode = "RGB (safetensors)"
            is_binarized = False
        spec_out = spec or model_type or "safetensors"

    return ModelInspection(
        path=str(path),
        spec=spec_out,
        input_mode=input_mode,
        is_binarized=is_binarized,
        input_height=height,
        codec_size=len(codec_chars),
        sample_chars="".join(codec_chars[:40]),
    )


def inspect_mlmodel(model_path: str | Path) -> ModelInspection:
    """Inspect a Kraken ``.mlmodel`` or ``.safetensors`` file before fine-tuning."""
    path = Path(model_path)
    path_str = str(model_path)

    if path.suffix.lower() == ".safetensors":
        # Always parse the safetensors header directly — fast, works offline without
        # triggering legacy CoreML loaders, and reads Kraken 7 ``kraken_meta`` accurately.
        return _inspect_safetensors_header(path)

    from kraken.lib import vgsl

    net = vgsl.TorchVGSLModel.load_model(path_str)
    spec = getattr(net, "spec", "")
    one_ch_mode = getattr(net, "one_channel_mode", None)

    m = re.match(r"\[(\d+),(\d+),(\d+),(\d+)", spec.strip())
    height = int(m.group(2)) if m else None
    channels = int(m.group(4)) if m else 1

    if channels == 3:
        input_mode = "RGB"
        is_binarized = False
    elif one_ch_mode == "L":
        input_mode = "grayscale (L)"
        is_binarized = False
    else:
        input_mode = "1-bit (BINARIZED)"
        is_binarized = True

    codec_chars = _extract_codec_chars(getattr(net, "codec", None))

    return ModelInspection(
        path=path_str,
        spec=spec,
        input_mode=input_mode,
        is_binarized=is_binarized,
        input_height=height,
        codec_size=len(codec_chars),
        sample_chars="".join(codec_chars[:40]),
    )


# ---------------------------------------------------------------------------
# Strict Greek-only codec building, safetensors pruning & constrained decoding
# ---------------------------------------------------------------------------


def build_greek_codec(
    config: NormalizationConfig | None = None,
    *,
    include_lowercase: bool = False,
) -> dict[str, list[int]]:
    """Build a deterministic 1-indexed prefix-free codec for the Greek Leiden NFD charset.

    Class ``0`` is reserved for the CTC blank symbol in Kraken, so labels start at ``1``.
    """
    cfg = config or NormalizationConfig()
    chars: set[str] = set(cfg.allowed_charset())
    if include_lowercase:
        chars.update(_DRAFT_LOWERCASE_GREEK)
    ordered = sorted(chars)
    return {ch: [idx] for idx, ch in enumerate(ordered, start=1)}


def _find_ctc_head_keys(tensor_names: list[str]) -> tuple[str, str]:
    """Locate the final CTC projection ``(weight_key, bias_key)`` in a PP-OCRv6 state dict."""
    for suffix_w, suffix_b in (
        (".nn.head.fc.weight", ".nn.head.fc.bias"),
        (".nn.head.fc2.weight", ".nn.head.fc2.bias"),
        ("head.fc.weight", "head.fc.bias"),
        ("head.fc2.weight", "head.fc2.bias"),
    ):
        w_hits = [k for k in tensor_names if k.endswith(suffix_w)]
        b_hits = [k for k in tensor_names if k.endswith(suffix_b)]
        if len(w_hits) == 1 and len(b_hits) == 1:
            return w_hits[0], b_hits[0]
    raise ValueError(
        f"Could not uniquely locate CTC head fc/fc2 weight & bias tensors among {len(tensor_names)} keys."
    )


def prune_safetensors_to_greek_codec(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    config: NormalizationConfig | None = None,
    include_lowercase: bool = False,
    blend_lowercase_into_uppercase: bool = False,
    lowercase_blend_weight: float = 0.30,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """Slice a multilingual Kraken ``.safetensors`` checkpoint down to strictly Greek Leiden NFD.

    Updates the CTC output head weight/bias tensors, ``num_classes``, and ``codec``
    inside ``kraken_meta`` so non-Greek Latin/Cyrillic/Hebrew/Arabic tokens literally
    do not exist in the model graph.
    """
    import torch
    from safetensors.torch import load_file, save_file

    src = Path(src_path)
    dst = Path(dst_path)
    if dst.exists() and dst.stat().st_size > 0 and not overwrite:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)

    header = _read_safetensors_header(src)
    top_meta = dict(header.get("__metadata__", {}) or {})
    if "kraken_meta" not in top_meta:
        raise ValueError(f"Missing 'kraken_meta' in safetensors file: {src}")

    kraken_meta = json.loads(top_meta["kraken_meta"])
    uid, model_meta = _unwrap_kraken_safetensors_meta(top_meta)
    if uid is None or uid not in kraken_meta:
        raise ValueError(f"Could not find model entry in 'kraken_meta' of {src}")

    raw_src_codec = model_meta.get("codec") or {}
    if isinstance(raw_src_codec, str):
        raw_src_codec = json.loads(raw_src_codec)
    src_codec: dict[str, list[int]] = {
        str(k): [int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)]
        for k, v in raw_src_codec.items()
    }

    target_codec = build_greek_codec(config=config, include_lowercase=include_lowercase)
    new_num_classes = len(target_codec) + 1  # +1 for CTC blank at index 0

    tensors = load_file(str(src), device="cpu")
    w_key, b_key = _find_ctc_head_keys(list(tensors.keys()))
    src_w = tensors[w_key]
    src_b = tensors[b_key]

    in_dim = src_w.shape[1]
    new_w = torch.empty((new_num_classes, in_dim), dtype=src_w.dtype)
    new_b = torch.zeros((new_num_classes,), dtype=src_b.dtype)

    # Row 0: CTC blank preserved verbatim
    new_w[0] = src_w[0]
    new_b[0] = src_b[0]

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _single_idx(ch: str) -> int | None:
        lbls = src_codec.get(ch)
        if lbls and len(lbls) == 1 and 0 < lbls[0] < src_w.shape[0]:
            return lbls[0]
        return None

    for ch, lbl_list in sorted(target_codec.items(), key=lambda kv: kv[1][0]):
        dst_idx = lbl_list[0]
        src_idx = _single_idx(ch)
        if src_idx is not None:
            w_row = src_w[src_idx].clone()
            b_val = src_b[src_idx].clone()
            if (
                blend_lowercase_into_uppercase
                and not include_lowercase
                and ch in _UPPER_TO_LOWER_GREEK
            ):
                lower_idxs = [
                    li for alt in _UPPER_TO_LOWER_GREEK[ch] if (li := _single_idx(alt)) is not None
                ]
                if lower_idxs:
                    avg_lw = src_w[lower_idxs].float().mean(dim=0).to(src_w.dtype)
                    avg_lb = src_b[lower_idxs].float().mean().to(src_b.dtype)
                    alpha = float(lowercase_blend_weight)
                    w_row = (1.0 - alpha) * w_row + alpha * avg_lw
                    b_val = (1.0 - alpha) * b_val + alpha * avg_lb
            new_w[dst_idx] = w_row
            new_b[dst_idx] = b_val
        else:
            # Rare missing numeral letters (Ϙ, Ϛ, Ϡ): small seeded init + suppressed bias
            new_w[dst_idx] = torch.randn((in_dim,), generator=gen, dtype=src_w.dtype) * 0.02
            new_b[dst_idx] = torch.tensor(-4.0, dtype=src_b.dtype)

    tensors[w_key] = new_w.contiguous()
    tensors[b_key] = new_b.contiguous()

    kraken_meta[uid]["num_classes"] = new_num_classes
    kraken_meta[uid]["codec"] = target_codec
    top_meta["kraken_meta"] = json.dumps(kraken_meta, ensure_ascii=False)

    tmp_path = dst.with_name(dst.name + ".tmp")
    try:
        save_file(tensors, str(tmp_path), metadata=top_meta)
        tmp_path.replace(dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dst


def verify_greek_only_model(
    model_path: str | Path,
    config: NormalizationConfig | None = None,
    *,
    allow_lowercase_greek: bool = False,
) -> tuple[bool, list[str]]:
    """Verify every grapheme in a model's codec belongs strictly to the Greek Leiden NFD charset.

    Returns ``(is_valid, sorted_unexpected_graphemes)``.
    """
    cfg = config or NormalizationConfig()
    allowed: set[str] = set(cfg.allowed_charset())
    if allow_lowercase_greek:
        allowed.update(_DRAFT_LOWERCASE_GREEK)

    c2l = _extract_model_codec_dict(model_path)
    if not c2l:
        return False, ["<empty_codec>"]

    unexpected: list[str] = []
    for grapheme in c2l.keys():
        norm_g = unicodedata.normalize("NFD", grapheme)
        if not norm_g or any(ch not in allowed for ch in norm_g):
            unexpected.append(grapheme)
    unexpected.sort()
    return (len(unexpected) == 0), unexpected


def make_greek_constrained_decoder(
    codec_c2l: dict[str, list[int]],
    config: NormalizationConfig | None = None,
    *,
    allow_lowercase_greek: bool = False,
):
    """Build a CTC greedy decoder that hard-masks every non-Greek output class to zero."""
    import torch
    from kraken.lib.ctc_decoder import greedy_decoder

    cfg = config or NormalizationConfig()
    allowed: set[str] = set(cfg.allowed_charset())
    if allow_lowercase_greek:
        allowed.update(_DRAFT_LOWERCASE_GREEK)

    allowed_labels: set[int] = {0}  # Always keep CTC blank
    for grapheme, lbls in codec_c2l.items():
        norm_g = unicodedata.normalize("NFD", str(grapheme))
        if norm_g and all(ch in allowed for ch in norm_g):
            for lbl in lbls:
                allowed_labels.add(int(lbl))

    sorted_allowed = sorted(allowed_labels)

    def _constrained_greedy_decoder(outputs, seq_lens=None):
        probs = torch.as_tensor(outputs)
        was_2d = probs.dim() == 2
        if was_2d:
            probs = probs.unsqueeze(0)
        num_classes = probs.shape[1]
        mask = torch.zeros((1, num_classes, 1), dtype=probs.dtype, device=probs.device)
        valid_idxs = [i for i in sorted_allowed if 0 <= i < num_classes]
        if valid_idxs:
            mask[0, valid_idxs, 0] = 1.0
        masked = probs * mask
        denom = masked.sum(dim=1, keepdim=True).clamp_min(1e-12)
        renorm = masked / denom
        return greedy_decoder(renorm.squeeze(0) if was_2d else renorm, seq_lens=seq_lens)

    return _constrained_greedy_decoder


def _resolve_kraken_device_args(device: str) -> tuple[str, Any]:
    """Translate ``'cuda:0'`` / ``'cpu'`` strings into Lightning/Kraken accelerator+device args."""
    dev = (device or "cpu").strip().lower()
    if dev.startswith("cuda"):
        if ":" in dev:
            idx_str = dev.split(":", 1)[1].strip()
            try:
                return "gpu", [int(idx_str)]
            except ValueError:
                pass
        return "gpu", [0]
    if dev == "mps":
        return "mps", 1
    return "cpu", 1


def load_kraken_recognizer(
    model_path: str | Path,
    *,
    device: str = "cuda:0",
    config: NormalizationConfig | None = None,
    restrict_to_greek: bool = True,
    allow_lowercase_greek: bool = False,
    batch_size: int = 8,
):
    """Load a Kraken 7 ``.safetensors`` or legacy ``.mlmodel`` recognizer.

    Returns ``predict_fn(pil_image, segmentation) -> list[ocr_record]``.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Recognizer model not found: {path}")

    major = kraken_major_version() or 0
    if major >= 7 or path.suffix.lower() == ".safetensors":
        from kraken.configs import RecognitionInferenceConfig
        from kraken.tasks import RecognitionTaskModel

        task_model = RecognitionTaskModel.load_model(str(path))
        codec_obj = getattr(task_model.net, "codec", None)
        c2l = getattr(codec_obj, "c2l", None) or _extract_model_codec_dict(path)

        decoder_fn = None
        if restrict_to_greek and c2l:
            decoder_fn = make_greek_constrained_decoder(
                c2l,
                config=config,
                allow_lowercase_greek=allow_lowercase_greek,
            )

        accel, dev_arg = _resolve_kraken_device_args(device)
        inf_kwargs: dict[str, Any] = {
            "accelerator": accel,
            "device": dev_arg,
            "precision": "32-true",
            "batch_size": max(1, int(batch_size)),
            "num_line_workers": 0,
            "bidi_reordering": False,
        }
        if decoder_fn is not None:
            inf_kwargs["decoder"] = decoder_fn

        inf_cfg = RecognitionInferenceConfig(**inf_kwargs)

        def _predict_v7(im, segmentation):
            if not getattr(segmentation, "lines", None):
                return []
            return list(task_model.predict(im, segmentation, inf_cfg))

        return _predict_v7

    # Legacy Kraken 5 / 6 path (.mlmodel only)
    from kraken import rpred
    from kraken.lib import models as kraken_models

    rec_net = kraken_models.load_any(str(path), device=device)

    def _predict_legacy(im, segmentation):
        if not getattr(segmentation, "lines", None):
            return []
        return list(rpred.rpred(rec_net, im, segmentation, bidi_reordering=False))

    return _predict_legacy


# ---------------------------------------------------------------------------
# Checkpoint discovery & Colab training CLI builder
# ---------------------------------------------------------------------------


def find_latest_checkpoint(checkpoint_dir: str | Path, prefix: str = "model") -> Path | None:
    """Find the most recent Kraken checkpoint (``.mlmodel``, ``.safetensors``, or ``.ckpt``)."""
    cdir = Path(checkpoint_dir)
    if not cdir.exists():
        return None

    numbered: list[tuple[int, int, Path]] = []
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)\.(mlmodel|safetensors)$")
    for f in cdir.iterdir():
        m = pat.match(f.name)
        if m:
            ext_rank = 1 if m.group(2) == "safetensors" else 0
            numbered.append((int(m.group(1)), ext_rank, f))

    if numbered:
        numbered.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return numbered[0][2]

    best_candidates = [
        cdir / f"{prefix}_best.mlmodel",
        cdir / f"{prefix}_best.safetensors",
        cdir / "best.safetensors",
        cdir / "checkpoint_best.safetensors",
        cdir / f"{prefix}.safetensors",
        cdir / f"{prefix}.mlmodel",
    ]
    for cand in best_candidates:
        if cand.exists():
            return cand

    # Kraken 7 Lightning checkpoints (prefer resuming interrupted .ckpt before metric weights)
    ckpt_numbered: list[tuple[int, Path]] = []
    ckpt_pat = re.compile(rf"^(?:{re.escape(prefix)}|checkpoint)[_-](?:epoch[=_-])?(\d+).*\.ckpt$")
    for f in cdir.iterdir():
        m = ckpt_pat.match(f.name)
        if m:
            ckpt_numbered.append((int(m.group(1)), f))
    if ckpt_numbered:
        ckpt_numbered.sort(key=lambda item: item[0], reverse=True)
        return ckpt_numbered[0][1]

    for last_name in (f"{prefix}_last.ckpt", "last.ckpt"):
        last_path = cdir / last_name
        if last_path.exists():
            return last_path

    return find_best_weights(cdir, prefix=prefix)


def find_best_weights(checkpoint_dir: str | Path, prefix: str = "model") -> Path | None:
    """Find the best deployable weights file (``.safetensors`` or ``.mlmodel``) in a checkpoint dir."""
    cdir = Path(checkpoint_dir)
    if not cdir.exists():
        return None

    exact_candidates = [
        cdir / f"{prefix}_best.safetensors",
        cdir / f"{prefix}_best.mlmodel",
        cdir / "best.safetensors",
        cdir / "checkpoint_best.safetensors",
        cdir / "model_best.safetensors",
    ]
    for cand in exact_candidates:
        if cand.exists():
            return cand

    # Kraken 7.3 saves best_<metric>.safetensors (highest validation char accuracy)
    metric_weights: list[tuple[float, Path]] = []
    metric_pat = re.compile(r"^best_([-+]?\d+(?:\.\d+)?)\.(safetensors|mlmodel)$")
    for f in cdir.iterdir():
        if not f.is_file():
            continue
        m = metric_pat.match(f.name)
        if m:
            try:
                metric_weights.append((float(m.group(1)), f))
            except ValueError:
                pass
    if metric_weights:
        metric_weights.sort(key=lambda item: (item[0], item[1].stat().st_mtime), reverse=True)
        return metric_weights[0][1]

    generic_best = sorted(
        (
            f
            for f in cdir.iterdir()
            if f.is_file()
            and f.suffix.lower() in (".safetensors", ".mlmodel")
            and "best" in f.name.lower()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if generic_best:
        return generic_best[0]

    numbered: list[tuple[int, Path]] = []
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)\.(mlmodel|safetensors)$")
    for f in cdir.iterdir():
        m = pat.match(f.name)
        if m:
            numbered.append((int(m.group(1)), f))
    if numbered:
        numbered.sort(key=lambda item: item[0], reverse=True)
        return numbered[0][1]

    return None


def detect_colab_precision() -> str:
    """Choose optimal Lightning/Kraken mixed precision for Colab Pro GPUs.

    - Ampere/Ada/Hopper (compute capability >= 8.0, e.g. A100/L4): ``bf16-mixed``
    - Volta/Turing (compute capability 7.x, e.g. Tesla T4/V100): ``16-mixed``
    - CPU or older GPUs: ``32-true``
    """
    try:
        import torch

        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability(0)
            if major >= 8:
                return "bf16-mixed"
            if major == 7:
                return "16-mixed"
    except Exception:
        pass
    return "32-true"


def build_ketos_train_command(
    *,
    train_data: str | Path,
    val_data: str | Path | None = None,
    output_prefix: str | Path = "checkpoints/papyri_model",
    format_type: str = "binary",
    base_model: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    resize: str = "fail",
    vgsl_spec: str = DEFAULT_PAPYRI_GRAYSCALE_VGSL,
    epochs: int = 40,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    lag: int = 10,
    workers: int = 4,
    precision: str | None = None,
    device: str = "cuda:0",
    augment: bool = True,
    normalization: str = "NFD",
    quit_mode: str = "early",
    min_epochs: int = 8,
    warmup: int | None = 80,
    cos_t_max: int | None = None,
    kraken_v7: bool = False,
) -> list[str]:
    """Construct a reproducible ``ketos train`` CLI argument list for Google Colab Pro."""
    prec = precision or detect_colab_precision()
    effective_cos_max = cos_t_max if cos_t_max is not None else epochs

    if kraken_v7:
        cmd: list[str] = [
            "ketos",
            "-d",
            device,
            "--precision",
            prec,
            "--workers",
            str(workers),
            "train",
            "-f",
            format_type,
            "-o",
            str(output_prefix),
            "-u",
            normalization,
            "-q",
            quit_mode,
            "-N",
            str(epochs),
            "--min-epochs",
            str(min_epochs),
            "-B",
            str(batch_size),
            "-r",
            str(learning_rate),
            "--lag",
            str(lag),
            "--schedule",
            "cosine",
            "--cos-max",
            str(effective_cos_max),
        ]
        if warmup is not None and warmup >= 0:
            cmd.extend(["--warmup", str(warmup)])
        if augment:
            cmd.append("--augment")

        if resume_checkpoint is not None:
            cmd.extend(["--resume", str(resume_checkpoint)])
        elif base_model is not None:
            cmd.extend(["--load", str(base_model), "--resize", resize])
        else:
            cmd.extend(["-s", vgsl_spec])

        if val_data is not None:
            cmd.extend(["-e", str(val_data)])

        train_str = str(train_data)
        if train_str.lower().endswith((".txt", ".lst")):
            cmd.extend(["-t", train_str])
        else:
            cmd.append(train_str)
        return cmd

    cmd = [
        "ketos",
        "train",
        "-d",
        device,
        "-f",
        format_type,
        "-o",
        str(output_prefix),
        "-u",
        normalization,
        "-N",
        str(epochs),
        "-B",
        str(batch_size),
        "-r",
        str(learning_rate),
        "--lag",
        str(lag),
        "--workers",
        str(workers),
        "--precision",
        prec,
        "--schedule",
        "cosine",
    ]

    if augment:
        cmd.append("--augment")

    if resume_checkpoint is not None and base_model is None:
        cmd.extend(["-i", str(resume_checkpoint), "--resize", resize])
    elif base_model is not None:
        cmd.extend(["-i", str(base_model), "--resize", resize])
    else:
        cmd.extend(["-s", vgsl_spec])

    if val_data is not None:
        cmd.extend(["-e", str(val_data)])

    cmd.append(str(train_data))
    return cmd


def build_ketos_train_command_auto(
    *,
    kraken_v7: bool | None = None,
    **kwargs,
) -> list[str]:
    """Auto-detect installed Kraken major version and build the matching ``ketos train`` CLI."""
    if kraken_v7 is None:
        major = kraken_major_version()
        kraken_v7 = major is not None and major >= 7
    return build_ketos_train_command(kraken_v7=kraken_v7, **kwargs)


def format_shell_command(cmd: list[str]) -> str:
    """Format a CLI argument list into a readable shell command string."""
    return " ".join(shlex.quote(arg) for arg in cmd)
