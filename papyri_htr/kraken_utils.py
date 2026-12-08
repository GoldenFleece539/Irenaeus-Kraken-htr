"""Kraken model inspection, VGSL specs, and Colab Pro training command helpers.

Key papyrological safeguards:
1. Checks whether a candidate pretrained `.mlmodel` expects 1-bit binarized
   images vs grayscale/RGB — binarization destroys faint ink and fiber cues on
   2nd-4th c. papyri, so binarized checkpoints are flagged automatically.
2. Provides a GroupNorm 120px grayscale VGSL spec as a clean fallback when
   training from scratch or if no grayscale Greek checkpoint is available.
3. Detects Colab GPU capabilities (A100/L4 -> bf16-mixed, T4 -> 16-mixed) and
   supports seamless auto-resume from the newest Google Drive checkpoint.
"""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import struct


# Default 120px-tall grayscale VGSL CRNN with GroupNorm (captures tall papyrus
# lines with supralinear nomina sacra overlines and infralinear descenders).
DEFAULT_PAPYRI_GRAYSCALE_VGSL = (
    "[1,120,0,1 Cr3,3,32,1,1 Gn32 Cr3,3,32,1,1 Gn32 Mp2,2,2,2 "
    "Cr3,3,64,1,1 Gn32 Cr3,3,64,1,1 Gn32 Mp2,2,2,2 "
    "Cr3,3,128,1,1 Gn32 Cr3,3,128,1,1 Gn32 "
    "S1(1x0)1,3 Lbx200 Do0.1,2 Lbx200 Do0.1,2 Lbx200 Do]"
)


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


def _extract_codec_chars(codec_obj) -> list[str]:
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


def _inspect_safetensors_header(path: Path) -> ModelInspection:
    """Inspect a ``.safetensors`` model header without requiring kraken runtime."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too small): {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(f"Corrupt safetensors header length in {path}")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    meta = header.get("__metadata__", {}) or {}

    spec = str(meta.get("spec", "") or "")
    model_type = str(meta.get("model_type", "") or meta.get("arch", "") or "")
    one_ch_mode = meta.get("one_channel_mode")

    codec_chars: list[str] = []
    if "codec" in meta:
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

    if meta.get("input_height") is not None:
        try:
            height = int(meta["input_height"])
        except (TypeError, ValueError):
            pass

    lower_hint = f"{path.name} {model_type} {spec}".lower()
    if "ppocr" in lower_hint or "pp-ocr" in lower_hint:
        input_mode = "RGB (PP-OCRv6)"
        is_binarized = False
        spec_out = spec or model_type or "PP-OCRv6"
        height = height or 48
    elif channels == 3 or str(one_ch_mode).upper() == "RGB":
        input_mode = "RGB"
        is_binarized = False
        spec_out = spec or model_type or "safetensors-rgb"
    elif one_ch_mode == "L":
        input_mode = "grayscale (L)"
        is_binarized = False
        spec_out = spec or model_type or "safetensors-grayscale"
    else:
        # Non-VGSL safetensors models default to non-binarized RGB/grayscale when ambiguous
        # unless VGSL explicitly specifies 1-channel binary mode.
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
        try:
            from kraken.lib import models as kraken_models

            loaded = kraken_models.load_any(path_str)
            inner = getattr(loaded, "nn", loaded)
            spec = str(getattr(inner, "spec", "") or getattr(loaded, "spec", "") or "")
            one_ch_mode = getattr(inner, "one_channel_mode", None) or getattr(
                loaded, "one_channel_mode", None
            )
            seg_type = getattr(loaded, "seg_type", None) or getattr(inner, "seg_type", None)
            model_type = str(
                getattr(loaded, "model_type", "")
                or getattr(inner, "model_type", "")
                or type(inner).__name__
            )
            codec_chars = _extract_codec_chars(
                getattr(loaded, "codec", None) or getattr(inner, "codec", None)
            )

            m = re.match(r"\[(\d+),(\d+),(\d+),(\d+)", spec.strip())
            height = int(m.group(2)) if m else getattr(inner, "height", None)
            channels = int(m.group(4)) if m else None

            if "ppocr" in f"{path.name} {model_type} {spec}".lower():
                input_mode = "RGB (PP-OCRv6)"
                is_binarized = False
                height = height or 48
            elif channels == 3 or str(seg_type).lower() == "bbox" and not spec:
                input_mode = "RGB"
                is_binarized = False
            elif one_ch_mode == "L":
                input_mode = "grayscale (L)"
                is_binarized = False
            elif m and channels == 1:
                input_mode = "1-bit (BINARIZED)"
                is_binarized = True
            else:
                input_mode = "RGB"
                is_binarized = False

            return ModelInspection(
                path=path_str,
                spec=spec or model_type,
                input_mode=input_mode,
                is_binarized=is_binarized,
                input_height=height,
                codec_size=len(codec_chars),
                sample_chars="".join(codec_chars[:40]),
            )
        except ImportError:
            return _inspect_safetensors_header(path)
        except Exception:
            if path.exists():
                return _inspect_safetensors_header(path)
            raise

    from kraken.lib import vgsl

    net = vgsl.TorchVGSLModel.load_model(path_str)
    spec = getattr(net, "spec", "")
    one_ch_mode = getattr(net, "one_channel_mode", None)

    # Parse [batch, height, width, channels ...] from VGSL spec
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
            # Prefer .mlmodel only on tie for backwards compatibility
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

    # Kraken 7.3 converted metric weights (e.g. best_0.0541.safetensors)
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

    # Any generic best*.safetensors/.mlmodel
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

    # Numbered epoch weights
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
    """Choose optimal Lightning/Kraken mixed precision for Colab Pro GPUs."""
    try:
        import torch

        if torch.cuda.is_available():
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return "bf16-mixed"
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
    resize: str = "union",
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
    kraken_v7: bool = False,
) -> list[str]:
    """Construct a reproducible ``ketos train`` CLI argument list for Google Colab Pro."""
    prec = precision or detect_colab_precision()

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
            "-N",
            str(epochs),
            "-B",
            str(batch_size),
            "-r",
            str(learning_rate),
            "--lag",
            str(lag),
            "--schedule",
            "cosine",
        ]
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
