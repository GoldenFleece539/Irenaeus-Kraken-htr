"""Dual-split dataset builder enforcing strict manuscript and folio boundaries.

Prevents the classic HTR pitfall where lines from the same papyrus scribe leak
across train/test splits:
- ``test_unseen_hands``: Entire held-out manuscripts (never seen during training)
  to measure genuine cross-manuscript generalization across 2nd-4th c. papyri.
- ``val_seen_hands``: Held-out folios from manuscripts present in ``train``
  (measuring transcription quality on unseen pages of known hands).
- ``train``: Remaining folios of training manuscripts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Iterable, Sequence


@dataclass
class FolioRecord:
    """Metadata for a single PAGE/ALTO XML folio included in dataset splits."""

    manuscript_id: str
    folio_id: str
    xml_path: str
    line_count: int = 0
    century: str = ""
    collection: str = ""


@dataclass
class DualSplitResult:
    """Output of dual-split partitioning."""

    train: list[FolioRecord]
    val_seen_hands: list[FolioRecord]
    test_unseen_hands: list[FolioRecord]

    def summary(self) -> dict[str, dict[str, int | list[str]]]:
        def _stats(items: list[FolioRecord]) -> dict[str, int | list[str]]:
            return {
                "folios": len(items),
                "lines": sum(r.line_count for r in items),
                "manuscripts": sorted({r.manuscript_id for r in items}),
            }

        return {
            "train": _stats(self.train),
            "val_seen_hands": _stats(self.val_seen_hands),
            "test_unseen_hands": _stats(self.test_unseen_hands),
        }


def build_dual_splits(
    records: Sequence[FolioRecord],
    *,
    held_out_manuscripts: Iterable[str] | None = None,
    unseen_manuscript_fraction: float = 0.2,
    seen_folio_val_fraction: float = 0.15,
    seed: int = 42,
) -> DualSplitResult:
    """Partition folios into train, val_seen_hands, and test_unseen_hands.

    Guarantees:
    1. Zero manuscript overlap between ``test_unseen_hands`` and ``train`` / ``val_seen_hands``.
    2. Zero folio overlap between ``train`` and ``val_seen_hands``.
    """
    rng = random.Random(seed)
    by_ms: dict[str, list[FolioRecord]] = {}
    for rec in records:
        by_ms.setdefault(rec.manuscript_id, []).append(rec)

    all_ms = sorted(by_ms.keys())
    if held_out_manuscripts is not None:
        test_ms = set(held_out_manuscripts)
        missing = test_ms - set(all_ms)
        if missing:
            raise ValueError(f"Requested held_out_manuscripts not found in records: {sorted(missing)}")
    else:
        shuffled_ms = list(all_ms)
        rng.shuffle(shuffled_ms)
        if len(shuffled_ms) <= 1:
            test_ms = set()
        else:
            n_test = max(1, int(round(len(shuffled_ms) * unseen_manuscript_fraction)))
            n_test = min(n_test, len(shuffled_ms) - 1)
            test_ms = set(shuffled_ms[:n_test])

    train_records: list[FolioRecord] = []
    val_records: list[FolioRecord] = []
    test_records: list[FolioRecord] = []

    for ms_id in all_ms:
        folios = sorted(by_ms[ms_id], key=lambda r: r.folio_id)
        if ms_id in test_ms:
            test_records.extend(folios)
            continue

        if len(folios) == 1:
            # Single-folio manuscript goes to train so val never empties a manuscript
            train_records.extend(folios)
            continue

        shuffled_folios = list(folios)
        rng.shuffle(shuffled_folios)
        n_val = max(1, int(round(len(shuffled_folios) * seen_folio_val_fraction)))
        n_val = min(n_val, len(shuffled_folios) - 1)
        val_records.extend(sorted(shuffled_folios[:n_val], key=lambda r: r.folio_id))
        train_records.extend(sorted(shuffled_folios[n_val:], key=lambda r: r.folio_id))

    return DualSplitResult(
        train=train_records,
        val_seen_hands=val_records,
        test_unseen_hands=test_records,
    )


def write_split_manifests(
    split_result: DualSplitResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write Kraken manifest .txt files (one XML path per line) + split summary JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for name, items in [
        ("train", split_result.train),
        ("val_seen_hands", split_result.val_seen_hands),
        ("test_unseen_hands", split_result.test_unseen_hands),
    ]:
        manifest_path = out / f"{name}.txt"
        manifest_path.write_text(
            "\n".join(rec.xml_path for rec in items) + ("\n" if items else ""),
            encoding="utf-8",
        )
        paths[name] = manifest_path

    summary_path = out / "split_summary.json"
    summary_payload = {
        "summary": split_result.summary(),
        "records": {
            "train": [asdict(r) for r in split_result.train],
            "val_seen_hands": [asdict(r) for r in split_result.val_seen_hands],
            "test_unseen_hands": [asdict(r) for r in split_result.test_unseen_hands],
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["summary"] = summary_path
    return paths


def build_stage_a_splits(
    xml_paths: Sequence[str | Path],
    *,
    val_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split Stage A PAGE XML folios into ``(train_xml_paths, val_xml_paths)`` without folio leakage.

    Stratifies per manuscript prefix (``<ms_id>_<folio>.xml``) so every multi-folio
    majuscule codex contributes to both training and validation.
    """
    rng = random.Random(seed)
    by_ms: dict[str, list[Path]] = {}
    for xp in xml_paths:
        p = Path(xp)
        ms_id = p.stem.split("_")[0]
        by_ms.setdefault(ms_id, []).append(p)

    train_out: list[str] = []
    val_out: list[str] = []
    for ms_id in sorted(by_ms.keys()):
        folios = sorted(by_ms[ms_id], key=lambda p: p.name)
        if len(folios) <= 1:
            train_out.extend(str(p) for p in folios)
            continue
        shuffled = list(folios)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_fraction)))
        n_val = min(n_val, len(shuffled) - 1)
        val_out.extend(str(p) for p in sorted(shuffled[:n_val], key=lambda p: p.name))
        train_out.extend(str(p) for p in sorted(shuffled[n_val:], key=lambda p: p.name))
    return train_out, val_out

