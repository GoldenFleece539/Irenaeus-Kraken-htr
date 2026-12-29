# Irenaeus-Kraken-htr

A **Greek-only Kraken HTR** pipeline and fine-tuned **PP-OCRv6 (small)** model (`kraken>=7.1.0`, `.safetensors`) specialized for **2nd–4th century CE early Christian Greek papyri** (Chester Beatty, Bodmer, and Oxyrhynchus biblical & Christian literary fragments). Designed for Google Colab (T4 / L4 / A100) with Google Drive persistence and **eScriptorium** compatibility.

## Latest Model & Results

The included **`best_0.8047.safetensors`** (Stage B, strictly **35 classes**: CTC blank + 34 Uppercase Greek Leiden NFD codepoints) replaces the earlier multilingual `best_0.0541.safetensors` baseline.

| Stage / Split | Full Rich-Diplomatic Accuracy | Base-Letter Accuracy | Out-of-Alphabet Chars | Report |
| :--- | ---: | ---: | ---: | :--- |
| **Previous baseline** (`best_0.0541.safetensors`) | 5.41% | — | 1,623 multilingual classes | — |
| **Stage A** (4th–5th c. majuscule codices, internal val) | **98.53%** | — | **0** | *(checkpoint on Drive)* |
| **Stage B** (2nd–4th c. papyri, internal val) | **80.47%** | — | **0** | [`best_0.8047.safetensors`](best_0.8047.safetensors) |
| **Eval: `val_seen_hands`** (269 lines) | **73.20%** | **76.77%** | **0** | [`reports/eval_val_seen_hands.md`](reports/eval_val_seen_hands.md) |
| **Eval: `test_unseen_hands`** (121 lines) | **54.93%** | **60.65%** | **0** | [`reports/eval_test_unseen_hands.md`](reports/eval_test_unseen_hands.md) |

## Design Specification

| Dimension | Choice |
| :--- | :--- |
| **Pipeline Scope** | Custom **text recognition (HTR)** model paired with Kraken's pretrained baseline segmenter (`blla.mlmodel`). |
| **Alphabet Constraint (Hard)** | **35-class Greek-only CTC head** (`CTC blank` + strictly **34 Uppercase Greek Leiden NFD codepoints**): non-Greek nodes are pruned from `ppocrv6_small_greek_leiden.safetensors` at the tensor level (lowercase-into-uppercase blend weight `0.30`), trained with `--resize fail`, and guarded by `make_greek_constrained_decoder()` at inference. |
| **Transcription Style** | **Strict diplomatic *scriptio continua*** — visible ink only, no editorial word spaces, no modern polytonic accents/breathings, abbreviated *nomina sacra*. |
| **Rich Leiden Encoding** | Combining underdot (`\u0323`), combining overline (`\u0304`), diaeresis (`\u0308`), high stop (`·`), apostrophe (`ʼ`), single-token physical lacuna (`…`, stripping `[...]` restorations), and illegible ink trace (`.`). |
| **Stage A (Warm-Start)** | **120 paired folios / 8,261 lines** across 4th–5th c. Greek biblical majuscule parchment codices (`GA05` Bezae, `GA03` Vaticanus, `GA032` Washingtonianus, `GA01` Sinaiticus). |
| **Stage B (Target Papyri)** | **176 paired folios / 3,667 lines across 36 papyri** (`P46`, `P45`, `P47`, `P72`, `P75`, 19 Oxyrhynchus NT papyri, and 12 DCLP/DDbDP + Figshare Christian papyri; see [`reports/dataset_audit.md`](reports/dataset_audit.md)). |
| **Model & Precision** | Non-binarized **Kraken PP-OCRv6 (small)** (`--resize fail`, `-u NFD`, `--augment`, explicit `--warmup`, `--cos-max`, `-q early`). Precision automatically selects `16-mixed` on T4 / V100 and `bf16-mixed` on L4 / A100. |
| **Evaluation** | **Dual split** (`val_seen_hands` + `test_unseen_hands` pinned unseen manuscripts `P45`, `P52`, `P90`, `P104`, `P115`, `POxy2603`) × **Dual Accuracy/CER** (Full Rich-Diplomatic vs. Base-Letter-Only, per-category Leiden F1, confusion matrix, and out-of-alphabet count = 0). |

## Quick Start on Google Colab

> **Colab dependency note:** All four notebooks pin `"transformers<5"` alongside `"kraken>=7.1.0"` to avoid Colab's `transformers` v5 check clashing with Kraken 7.3's `safetensors~=0.7.0` pin. If you install into a fresh runtime, restart the session once after the install cell completes.

1. **`notebooks/00_download_datasets.ipynb`**: Downloads Stage A & Stage B datasets, builds `ppocrv6_small_greek_leiden.safetensors` & `ppocrv6_small_greek_draft.safetensors`, and updates `reports/dataset_audit.md`.
2. **`notebooks/01_data_prep_and_alignment.ipynb`**: Runs Greek-only two-pass DP alignment (filtering `<12px` micro-baselines and clearing unmatched DP lines), validates 0 out-of-schema characters across every XML, writes leak-free folio splits, and compiles `.arrow` datasets.
3. **`notebooks/02_train_and_evaluate_kraken.ipynb`** *(GPU runtime: T4 / L4 / A100)*: Trains Stage A warm-start → Stage B fine-tuning locked to the 35-class Greek-only codec (`--resize fail`), and evaluates via Kraken 7 `RecognitionTaskModel` (`load_kraken_recognizer`).
4. **`notebooks/03_inference_and_export.ipynb`**: Transcribes new papyrus photos into Greek-only diplomatic `.txt`, eScriptorium-compatible `PAGE XML` & `ALTO XML`, and annotated visual overlays.

## Local Testing

```bash
pip install -e ".[dev]"
pytest -v
```

## License

See [`LICENSE`](LICENSE).
